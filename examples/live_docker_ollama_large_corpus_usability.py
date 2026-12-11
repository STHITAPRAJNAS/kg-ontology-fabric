"""
Large-Corpus Multi-Domain / 18-Subdomain Live Usability & Paired Retrieval Benchmark
on Docker PostgreSQL 16 (`kg_app_user` `NOBYPASSRLS`) + Neo4j 5 + Local Ollama
(`qwen3:8b` LLM + `nomic-embed-text` 768-d Neural Embeddings).

Corpus & Topology (Zero Toy Prose — Real Public Wikipedia + Physical SQLite + 4 OKF Bundles):
  - 6 Top-Level Domains & 18 Hierarchical Subdomains (up to 3 levels deep:
    `cloud/containers/service_mesh` and `finance/treasury/derivatives`)
  - 54 Full-Text Wikipedia Articles fetched via Wikimedia API (~1,200+ chunks)
  - 4 Built-in OKF Domain/Subdomain Bundles (`enterprise_finance`, `payments_sre`,
    `financial_risk`, `healthcare_clinical`)
  - 1 Physical 6-Table Relational SQLite Database (`SchemaOntologyInducer`)
  - 23 Knowledge Bases across 2 isolated DB tenants (`T_ENT`, `T_PARTNER`) +
    cross-tenant `SHARED_TENANT_ID = '__shared__'` and 4 ABAC groups
    (`public`, `treasury`, `secops`, `clinical`).

Empirical Honesty Guarantees:
  - Freezes source tree SHA-256 hash (`src/enterprise_kg_fabric/**/*.py`) before execution.
  - Scores empty/failed retrieval outputs as 0.
  - Reports Wilson 95% confidence intervals, exact two-sided McNemar p-value,
    and lists every GraphRAG loss alongside wins.
  - Reports all `KGQualityAuditor` findings (including unused schema / orphan warnings).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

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
    WarehouseConnectorConfig,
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
APP_PASS = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD") or f"rls_lg_{secrets.token_hex(8)}"
APP_DSN = f"postgresql://{APP_ROLE}:{APP_PASS}@{PG_HOST_PORT_DB}"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", "local_dev_only")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_LLM = os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b")
OLLAMA_EMB = os.getenv("KG_FABRIC_EMBEDDING_MODEL", "nomic-embed-text")
CANONICAL_DIM = 256
CHUNKS_EXTRACTED_PER_WIKI_KB = int(os.getenv("KG_FABRIC_LARGE_BENCH_CHUNKS_PER_KB", "8"))

RUN_ID = uuid.uuid4().hex[:6]
T_ENT = f"t_lg_ent_{RUN_ID}"
T_PARTNER = f"t_lg_partner_{RUN_ID}"
T_RT = f"t_lg_rt_{RUN_ID}"

# 6 Top-Level Domains -> 18 Hierarchical Subdomains (54 Real Wikipedia Articles)
# Tuple: (subdomain_path, shared_across_tenants, acl_groups, [wikipedia_titles])
CORPUS_BLUEPRINT: list[tuple[str, bool, list[str], list[str]]] = [
    # 1. cloud (3 subdomains, up to 3 levels deep)
    ("cloud/containers", False, ["public"], ["Kubernetes", "Docker (software)", "Containerd"]),
    ("cloud/containers/service_mesh", False, ["public"], ["Envoy (software)", "Service mesh", "Linkerd"]),
    ("cloud/observability", False, ["public"], ["Prometheus (software)", "Grafana", "OpenTelemetry"]),
    # 2. data (3 subdomains)
    ("data/relational", False, ["public"], ["PostgreSQL", "SQLite", "ACID"]),
    ("data/graph", False, ["public"], ["Neo4j", "Graph database", "Resource Description Framework"]),
    ("data/streaming", False, ["public"], ["Apache Kafka", "Apache Flink", "Apache Spark"]),
    # 3. security (3 subdomains, mixed public + secops ABAC)
    ("security/cryptography", False, ["public"], ["Transport Layer Security", "OpenSSL", "Public-key cryptography"]),
    ("security/vulnerabilities", False, ["secops"], ["Log4Shell", "Heartbleed", "Common Vulnerabilities and Exposures"]),
    ("security/access_control", False, ["public"], ["Zero trust security model", "Role-based access control", "OAuth"]),
    # 4. compliance (3 subdomains in SHARED_TENANT_ID = '__shared__', mixed public + secops ABAC)
    (
        "compliance/privacy",
        True,
        ["public"],
        [
            "General Data Protection Regulation",
            "Health Insurance Portability and Accountability Act",
            "California Consumer Privacy Act",
        ],
    ),
    (
        "compliance/financial_audit",
        True,
        ["public"],
        [
            "Sarbanes-Oxley Act",
            "Payment Card Industry Data Security Standard",
            "Basel III",
        ],
    ),
    (
        "compliance/security_standards",
        True,
        ["secops"],
        [
            "ISO/IEC 27001",
            "NIST Cybersecurity Framework",
            "System and Organization Controls",
        ],
    ),
    # 5. finance (3 subdomains, up to 3 levels deep, mixed public + treasury ABAC)
    ("finance/payments", False, ["public"], ["SWIFT", "Automated clearing house", "Single Euro Payments Area"]),
    ("finance/treasury", False, ["treasury"], ["Repurchase agreement", "Sovereign wealth fund", "Central bank"]),
    (
        "finance/treasury/derivatives",
        False,
        ["treasury"],
        ["Interest rate swap", "Credit valuation adjustment", "Credit default swap"],
    ),
    # 6. healthcare (3 subdomains, mixed public + clinical ABAC)
    (
        "healthcare/clinical_trials",
        False,
        ["clinical"],
        ["Clinical trial", "Randomized controlled trial", "Food and Drug Administration"],
    ),
    (
        "healthcare/informatics",
        False,
        ["public"],
        ["Fast Healthcare Interoperability Resources", "Health Level 7", "Electronic health record"],
    ),
    (
        "healthcare/pharmacology",
        False,
        ["clinical"],
        ["Pharmacokinetics", "Monoclonal antibody", "Adverse drug reaction"],
    ),
]

# 36 Grounded Evaluation Queries across all 6 domains & 18 subdomains
# Tuple: (query_id, category, query_text, required_article_or_entity_groups)
# A group is satisfied if ANY case-insensitive alias in that group appears in top-5 retrieved chunks/facts.
EVAL_QUERIES: list[tuple[str, str, str, list[list[str]]]] = [
    # Direct & Cross-Section Technical Queries (12)
    ("Q01", "direct", "How does Kubernetes orchestrate containerized workloads alongside containerd?", [["kubernetes"], ["containerd"]]),
    ("Q02", "direct", "How do Envoy proxy and Linkerd implement a cloud-native service mesh?", [["envoy"], ["service mesh"], ["linkerd"]]),
    ("Q03", "direct", "How are Prometheus metrics visualized in Grafana and traced with OpenTelemetry?", [["prometheus"], ["grafana"]]),
    ("Q04", "direct", "How does PostgreSQL guarantee ACID database transaction properties?", [["postgresql"], ["acid"]]),
    ("Q05", "direct", "How do Neo4j property graphs differ from Resource Description Framework RDF triples?", [["neo4j"], ["resource description framework", "rdf"]]),
    ("Q06", "direct", "How do Apache Kafka event streams integrate with Apache Flink stateful stream processing?", [["apache kafka", "kafka"], ["apache flink", "flink"]]),
    ("Q07", "direct", "What caused the Heartbleed vulnerability in the OpenSSL Transport Layer Security implementation?", [["heartbleed"], ["openssl"]]),
    ("Q08", "direct", "How does Log4Shell relate to Common Vulnerabilities and Exposures CVE tracking?", [["log4shell"], ["common vulnerabilities and exposures", "cve"]]),
    ("Q09", "direct", "How do OAuth authorization tokens complement role-based access control in a zero trust model?", [["oauth"], ["role-based access control", "rbac"], ["zero trust"]]),
    ("Q10", "direct", "How do SWIFT messaging and Single Euro Payments Area SEPA clear cross-border euro transfers?", [["swift"], ["single euro payments area", "sepa"]]),
    ("Q11", "direct", "How does Fast Healthcare Interoperability Resources FHIR modernize Health Level 7 electronic health records?", [["fast healthcare interoperability resources", "fhir"], ["health level 7", "hl7"]]),
    ("Q12", "direct", "How are randomized controlled trials evaluated by the Food and Drug Administration for adverse drug reactions?", [["randomized controlled trial"], ["food and drug administration", "fda"]]),
    # Multi-Subdomain & Shared Compliance Cross-Domain Queries (12)
    ("Q13", "cross_domain", "Which European privacy regulation GDPR and US healthcare law HIPAA govern electronic health records?", [["general data protection regulation", "gdpr"], ["health insurance portability", "hipaa"], ["electronic health record"]]),
    ("Q14", "cross_domain", "How do Payment Card Industry Data Security Standard PCI DSS and Transport Layer Security protect payment networks?", [["payment card industry", "pci"], ["transport layer security", "tls"]]),
    ("Q15", "cross_domain", "How does Basel III capital regulation interact with Credit valuation adjustment CVA on interest rate swaps?", [["basel iii"], ["credit valuation adjustment", "cva"], ["interest rate swap"]]),
    ("Q16", "cross_domain", "How do central banks use repurchase agreements repos for intraday liquidity alongside sovereign wealth funds?", [["central bank"], ["repurchase agreement"], ["sovereign wealth fund"]]),
    ("Q17", "cross_domain", "How do ISO/IEC 27001 and the NIST Cybersecurity Framework structure access control and vulnerability management?", [["iso/iec 27001", "27001"], ["nist cybersecurity framework"]]),
    ("Q18", "cross_domain", "How do Sarbanes-Oxley Act SOX and System and Organization Controls SOC audits verify financial ledger integrity?", [["sarbanes-oxley", "sarbanes"], ["system and organization controls", "soc"]]),
    ("Q19", "cross_domain", "Compare Linkerd and Envoy service meshes running on Docker and Kubernetes clusters.", [["linkerd"], ["service mesh"], ["kubernetes"]]),
    ("Q20", "cross_domain", "Compare SQLite embedded relational storage with PostgreSQL client-server ACID databases.", [["sqlite"], ["postgresql"]]),
    ("Q21", "cross_domain", "Compare Apache Spark batch analytics and Apache Flink stream processing over Apache Kafka topics.", [["apache spark"], ["apache flink"], ["apache kafka"]]),
    ("Q22", "cross_domain", "How do credit default swaps and interest rate swaps expose counterparties to credit valuation adjustment risk?", [["credit default swap"], ["interest rate swap"], ["credit valuation adjustment"]]),
    ("Q23", "cross_domain", "How does pharmacokinetics guide dosing of monoclonal antibody therapies in clinical trials?", [["pharmacokinetics"], ["monoclonal antibody"], ["clinical trial"]]),
    ("Q24", "cross_domain", "How does the California Consumer Privacy Act CCPA compare to the General Data Protection Regulation GDPR?", [["california consumer privacy act", "ccpa"], ["general data protection regulation", "gdpr"]]),
    # Cross-Plane OKF + Relational Warehouse + Raw Corpus Queries (12)
    ("Q25", "hybrid_okf", "How does nordic-sovereign-fund draw liquidity from ecb-intraday-repo-line and clear into euroclear-main-account?", [["nordic-sovereign-fund"], ["ecb-intraday-repo-line"], ["euroclear-main-account"]]),
    ("Q26", "hybrid_okf", "How is CommercialInvoice inv-2026-8840 billed to Customer acme-emea-corp and settled into euroclear-main-account?", [["inv-2026-8840"], ["acme-emea-corp"], ["euroclear-main-account"]]),
    ("Q27", "hybrid_okf", "Which incident playbook governs payment-router-01 and what settlement ledger aurora-ledger-primary does it write to?", [["payment-router-01"], ["aurora-ledger-primary"], ["playbook-ledger-failover"]]),
    ("Q28", "hybrid_okf", "How does sovereign-cva-limit constrain global-rates-desk using net-counterparty-ead under Basel III?", [["sovereign-cva-limit"], ["global-rates-desk"], ["net-counterparty-ead"]]),
    ("Q29", "hybrid_okf", "In clinical oncology, which protocol and drug formulation are tracked in the healthcare_clinical OKF bundle?", [["protocol", "oncology", "trial", "formulation"]]),
    ("Q30", "hybrid_okf", "What public-key cryptography mechanisms underpin OpenSSL and Transport Layer Security handshakes?", [["public-key cryptography"], ["openssl"], ["transport layer security"]]),
    ("Q31", "hybrid_okf", "How do automated clearing house ACH batch transfers differ from SWIFT international payment messaging?", [["automated clearing house"], ["swift"]]),
    ("Q32", "hybrid_okf", "How do graph databases represent connected entities compared to relational SQLite and PostgreSQL tables?", [["graph database"], ["postgresql", "sqlite"]]),
    ("Q33", "hybrid_okf", "Across enterprise cloud observability, how do OpenTelemetry, Prometheus, and Grafana work together?", [["opentelemetry"], ["prometheus"], ["grafana"]]),
    ("Q34", "hybrid_okf", "What role do central banks and repurchase agreements play in sovereign treasury liquidity?", [["central bank"], ["repurchase agreement"]]),
    ("Q35", "hybrid_okf", "What security standards ISO/IEC 27001 and PCI DSS apply to financial and payment infrastructure?", [["27001"], ["payment card industry", "pci"]]),
    ("Q36", "hybrid_okf", "How are monoclonal antibody adverse drug reactions monitored in randomized controlled trials?", [["monoclonal antibody"], ["adverse drug reaction"], ["randomized controlled trial"]]),
]


def compute_code_tree_sha256() -> str:
    h = hashlib.sha256()
    src_root = ROOT / "src" / "enterprise_kg_fabric"
    for p in sorted(src_root.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def wilson_95_ci(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    phat = successes / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p(b_wins: int, c_wins: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b_wins vs c_wins)."""
    discordant = b_wins + c_wins
    if discordant == 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) / (2**discordant)
    return round(min(1.0, 2.0 * tail), 6)


async def fetch_wikipedia_articles(titles: list[str]) -> dict[str, str]:
    """Fetches unmodified full-text Wikipedia articles via Wikimedia Action API."""
    headers = {
        "User-Agent": "EnterpriseKGOntologyFabricBenchmark/0.3 (https://github.com/STHITAPRAJNAS/kg-ontology-fabric)"
    }
    sem = asyncio.Semaphore(10)
    out: dict[str, str] = {}

    async with httpx.AsyncClient(headers=headers, timeout=30.0, follow_redirects=True) as client:

        async def _one(title: str) -> None:
            async with sem:
                resp = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "format": "json",
                        "prop": "extracts",
                        "explaintext": 1,
                        "redirects": 1,
                        "titles": title,
                    },
                )
                resp.raise_for_status()
                pages = resp.json().get("query", {}).get("pages", {})
                for page in pages.values():
                    txt = str(page.get("extract") or "").strip()
                    if txt:
                        out[title] = txt
                        return
                raise RuntimeError(f"Wikipedia returned empty extract for '{title}'")

        await asyncio.gather(*[_one(t) for t in titles])
    return out


def create_sample_enterprise_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE settlement_accounts (
                account_id TEXT PRIMARY KEY,
                bic_code TEXT NOT NULL,
                currency_code TEXT NOT NULL
            );
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY,
                legal_name TEXT NOT NULL,
                country_code TEXT NOT NULL,
                default_account_id TEXT REFERENCES settlement_accounts(account_id)
            );
            CREATE TABLE sovereign_counterparties (
                customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
                sovereign_rating TEXT NOT NULL,
                central_bank_flag INTEGER NOT NULL
            );
            CREATE TABLE commercial_invoices (
                invoice_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                amount_eur REAL NOT NULL,
                due_date TEXT NOT NULL
            );
            CREATE TABLE repo_facilities (
                facility_id TEXT PRIMARY KEY,
                counterparty_id TEXT NOT NULL REFERENCES sovereign_counterparties(customer_id),
                settlement_account_id TEXT NOT NULL REFERENCES settlement_accounts(account_id),
                committed_limit_eur REAL NOT NULL
            );
            CREATE TABLE compliance_audits (
                audit_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL REFERENCES settlement_accounts(account_id),
                standard_code TEXT NOT NULL,
                passed_flag INTEGER NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


async def as_principal(principal: AuthPrincipal, coro_fn: Any) -> Any:
    tok = set_current_principal(principal)
    try:
        return await coro_fn()
    finally:
        reset_current_principal(tok)


def score_blob_against_groups(blob_lower: str, groups: list[list[str]]) -> tuple[float, bool]:
    if not blob_lower.strip():
        return 0.0, False
    hits = sum(1 for grp in groups if any(alias.lower() in blob_lower for alias in grp))
    frac = hits / len(groups)
    return frac, (hits == len(groups))


async def main() -> None:
    t_suite_start = time.perf_counter()
    code_sha256 = compute_code_tree_sha256()
    print(
        f"=== Large-Corpus Multi-Domain Live Usability Benchmark (run={RUN_ID}) ===\n"
        f"  Code SHA256 : {code_sha256}\n"
        f"  Postgres    : {PG_HOST_PORT_DB} as {APP_ROLE} (NOBYPASSRLS)\n"
        f"  Neo4j       : {NEO4J_URI}\n"
        f"  Ollama      : {OLLAMA_URL} | LLM={OLLAMA_LLM} | Embed={OLLAMA_EMB}"
    )

    emb = OllamaEmbeddingProvider(
        default_dim=CANONICAL_DIM,
        model_name=OLLAMA_EMB,
        base_url=OLLAMA_URL,
        batch_size=32,
        timeout_sec=120.0,
        fallback_on_error=False,
    )
    llm = StructuredLLMExtractorAdapter(
        provider="ollama",
        model_name=OLLAMA_LLM,
        use_live_llm=True,
        ollama_base_url=OLLAMA_URL,
        ollama_timeout_sec=180.0,
    )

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
        llm_concurrency=4,
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
        domain_pack="unified",
    )

    plat_admin = AuthPrincipal(
        subject="platform_admin",
        tenant_id="*",
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "treasury", "secops", "clinical"],
        is_admin=True,
    )
    ent_admin = AuthPrincipal(
        subject="ent_chief_architect",
        tenant_id=T_ENT,
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "treasury", "secops", "clinical"],
        is_admin=True,
    )
    ent_public = AuthPrincipal(
        subject="ent_general_analyst",
        tenant_id=T_ENT,
        roles={"reader"},
        acl_groups=["public"],
    )
    ent_treasury = AuthPrincipal(
        subject="ent_treasury_quant",
        tenant_id=T_ENT,
        roles={"reader", "writer"},
        acl_groups=["public", "treasury"],
    )
    partner_secops = AuthPrincipal(
        subject="partner_secops_auditor",
        tenant_id=T_PARTNER,
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "secops"],
        is_admin=True,
    )

    shared_kb_ids: list[str] = []
    ent_wiki_kb_ids: list[str] = []
    okf_kb_ids: list[str] = []
    timings_sec: dict[str, float] = {}
    sqlite_tmp = Path(tempfile.gettempdir()) / f"kg_fabric_lg_{RUN_ID}.sqlite3"

    try:
        # Clean stale shared benchmark KBs if any
        for skb in await as_principal(
            plat_admin, lambda: svc.vector_store.list_registered_kbs(tenant_id=SHARED_TENANT_ID)
        ):
            if skb.kb_id.startswith(("kb_shared_reg_", "kb_lg_")):
                await as_principal(
                    plat_admin, lambda kid=skb.kb_id: svc.unregister_kb(SHARED_TENANT_ID, kid)
                )

        # ------------------------------------------------------------------
        # Stage 1: Fetch 54 Full Wikipedia Articles & Embed All Chunks via Ollama `nomic-embed-text`
        # ------------------------------------------------------------------
        all_titles = [t for _, _, _, titles in CORPUS_BLUEPRINT for t in titles]
        print(f"\n[Stage 1] Fetching {len(all_titles)} full-text Wikipedia articles across 6 domains / 18 subdomains...")
        t0 = time.perf_counter()
        articles = await fetch_wikipedia_articles(all_titles)
        timings_sec["stage1a_wikipedia_fetch"] = round(time.perf_counter() - t0, 2)
        total_chars = sum(len(v) for v in articles.values())
        print(f"  Fetched {len(articles)} articles ({total_chars:,} chars) in {timings_sec['stage1a_wikipedia_fetch']}s")

        t0 = time.perf_counter()
        total_wiki_chunks = 0
        shared_wiki_chunks = 0
        for sub_path, is_shared, acls, titles in CORPUS_BLUEPRINT:
            slug = sub_path.replace("/", "_")
            kb_id = f"kb_lg_{slug}_{RUN_ID}"
            if is_shared:
                shared_kb_ids.append(kb_id)
            else:
                ent_wiki_kb_ids.append(kb_id)
            docs = [
                RawDocumentInput(
                    doc_id=f"wiki_{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')}",
                    kb_id=kb_id,
                    tenant_id=SHARED_TENANT_ID if is_shared else T_ENT,
                    shared_across_tenants=is_shared,
                    domain_tag=sub_path,
                    title=title,
                    source_uri=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    acl_groups=acls,
                    content=articles[title],
                )
                for title in titles
            ]
            actor = plat_admin if is_shared else ent_admin
            created = await as_principal(
                actor, lambda d=docs: svc.ingest_raw_documents(d, native_kb_dim=768)
            )
            total_wiki_chunks += len(created)
            if is_shared:
                shared_wiki_chunks += len(created)
        timings_sec["stage1b_ollama_embed_and_pg_ingest"] = round(time.perf_counter() - t0, 2)
        embed_rate = round(total_wiki_chunks / max(0.01, timings_sec["stage1b_ollama_embed_and_pg_ingest"]), 1)
        print(
            f"  Embedded & ingested {total_wiki_chunks:,} chunks ({shared_wiki_chunks} in __shared__) across "
            f"18 subdomain KBs in {timings_sec['stage1b_ollama_embed_and_pg_ingest']}s ({embed_rate} chunks/s)"
        )

        # ------------------------------------------------------------------
        # Stage 2: Multi-Source Ontology Induction (`qwen3:8b` + 4 OKF Bundles + Physical SQLite Schema)
        # ------------------------------------------------------------------
        print("\n[Stage 2] Staging 4 Built-in OKF Bundles, Relational SQLite Schema & Live `qwen3:8b` Ontology Proposals...")
        t0 = time.perf_counter()
        okf_proposal_ids: list[str] = []
        for b_name in ("enterprise_finance", "payments_sre", "financial_risk", "healthcare_clinical"):
            okf_kb = f"kb_lg_okf_{b_name}_{RUN_ID}"
            okf_kb_ids.append(okf_kb)
            rep = await as_principal(
                ent_admin,
                lambda bn=b_name, kid=okf_kb: svc.ingest_okf_bundle(
                    OKFBundleIngestionRequest(
                        tenant_id=T_ENT,
                        kb_id=kid,
                        builtin_bundle=bn,
                        stage_as_proposal=True,
                        default_acl_groups=["public"],
                    )
                ),
            )
            assert rep.proposal_id is not None and not rep.unresolved_links
            okf_proposal_ids.append(rep.proposal_id)

        # Physical SQLite warehouse schema -> domain OWL classes, semantic FKs, & shared-PK `SUBCLASS_OF`
        create_sample_enterprise_sqlite(sqlite_tmp)
        os.environ[f"KG_FABRIC_CONN_SQLITE_{RUN_ID.upper()}"] = str(sqlite_tmp)
        conn_cfg = await as_principal(
            plat_admin,
            lambda: svc.register_warehouse_connector(
                WarehouseConnectorConfig(
                    connector_id=f"conn_lg_fin_{RUN_ID}",
                    tenant_id=T_ENT,
                    platform="sqlite",
                    kb_id=f"kb_lg_sqlite_{RUN_ID}",
                    domain_tag="finance/warehouse",
                    sqlite_path=str(sqlite_tmp),
                    induce_domain_ontology=True,
                )
            ),
        )
        sync_wh = await as_principal(
            ent_admin,
            lambda: svc.sync_warehouse_connector(T_ENT, conn_cfg.connector_id, auto_build_graph=False),
        )

        # Live `qwen3:8b` bottom-up ontology induction across all 15 enterprise Wikipedia KBs (sub-linear centroid sampling!)
        wiki_prop = await as_principal(
            ent_admin,
            lambda: svc.create_ontology_proposal(
                CreateOntologyProposalRequest(
                    tenant_id=T_ENT,
                    title="Live qwen3:8b bottom-up ontology across 15 enterprise Wikipedia KBs",
                    induce_from_kbs=True,
                    kb_ids=ent_wiki_kb_ids,
                )
            ),
        )
        # Live `qwen3:8b` steward review comment revision on `enterprise_finance` proposal
        cmt_res = await as_principal(
            ent_admin,
            lambda: svc.comment_on_ontology_proposal(
                okf_proposal_ids[0],
                CommentOntologyProposalRequest(
                    tenant_id=T_ENT,
                    target_concept="SovereignCounterparty",
                    comment="Add synonym OfficialMonetaryInstitution to SovereignCounterparty and keep status APPROVED.",
                    auto_apply_comment=True,
                ),
            ),
        )
        for pid in [*okf_proposal_ids, wiki_prop.proposal_id]:
            await as_principal(
                ent_admin,
                lambda p=pid: svc.merge_ontology_proposal(
                    p, MergeOntologyProposalRequest(tenant_id=T_ENT, auto_build_graph=False)
                ),
            )
        # Induce `__shared__` compliance ontology as platform_admin
        shared_tbox, shared_ind_rep = await as_principal(
            plat_admin, lambda: svc.induce_and_align_ontology(tenant_id=SHARED_TENANT_ID)
        )
        ent_tbox = await svc.load_or_get_tbox(T_ENT)
        timings_sec["stage2_multi_source_ontology_governance"] = round(time.perf_counter() - t0, 2)
        print(
            f"  Merged 5 proposals + SQLite schema ({sync_wh.tables_crawled} tables) in {timings_sec['stage2_multi_source_ontology_governance']}s -> "
            f"T_ENT TBox v{ent_tbox.version} ({len(ent_tbox.classes)} classes, {len(ent_tbox.relations)} relations) | "
            f"__shared__ TBox ({len(shared_tbox.classes)} classes, {len(shared_tbox.relations)} relations) | "
            f"steward revision_mode={cmt_res['comment']['revision_mode']}"
        )

        # ------------------------------------------------------------------
        # Stage 3: Balanced Multi-Subdomain Live `qwen3:8b` KG Extraction
        # ------------------------------------------------------------------
        print(
            f"\n[Stage 3] Extracting Knowledge Graph with Live `qwen3:8b` "
            f"(all 4 OKF bundles + SQLite warehouse + {CHUNKS_EXTRACTED_PER_WIKI_KB} chunks/KB across all 18 Wikipedia subdomains)..."
        )
        t0 = time.perf_counter()
        # 3a. Extract __shared__ compliance KBs (bounded slice per KB)
        shared_kg_rep = await as_principal(
            plat_admin,
            lambda: svc.build_or_update_knowledge_graph(
                tenant_id=SHARED_TENANT_ID,
                incremental=True,
                max_chunks_per_kb=CHUNKS_EXTRACTED_PER_WIKI_KB,
                refresh_communities=True,
            ),
        )
        # 3b. Extract all OKF + SQLite KBs completely
        okf_and_sql_kbs = [
            *okf_kb_ids,
            f"kb_lg_sqlite_{RUN_ID}",
            f"kb_lg_sqlite_{RUN_ID}_domain_onto",
        ]
        okf_kg_rep = await as_principal(
            ent_admin,
            lambda: svc.build_or_update_knowledge_graph(
                tenant_id=T_ENT,
                incremental=True,
                kb_ids=okf_and_sql_kbs,
                refresh_communities=False,
            ),
        )
        # 3c. Extract balanced slice across all 15 T_ENT Wikipedia subdomain KBs + Leiden community detection
        wiki_kg_rep = await as_principal(
            ent_admin,
            lambda: svc.build_or_update_knowledge_graph(
                tenant_id=T_ENT,
                incremental=True,
                kb_ids=ent_wiki_kb_ids,
                max_chunks_per_kb=CHUNKS_EXTRACTED_PER_WIKI_KB,
                validate_shacl=True,
                refresh_communities=True,
            ),
        )
        timings_sec["stage3_qwen_kg_extraction_and_er"] = round(time.perf_counter() - t0, 2)
        total_extracted_chunks = (
            shared_kg_rep.delta_chunks_extracted
            + okf_kg_rep.delta_chunks_extracted
            + wiki_kg_rep.delta_chunks_extracted
        )
        ent_dlq = await as_principal(ent_admin, lambda: svc.list_dlq_records_async(T_ENT))
        shared_dlq = await as_principal(plat_admin, lambda: svc.list_dlq_records_async(SHARED_TENANT_ID))
        neo_ent_nodes = await neo.get_all_entities(T_ENT)
        neo_shared_nodes = await neo.get_all_entities(SHARED_TENANT_ID)
        neo_domains_populated = sorted({e.domain_path for e in [*neo_ent_nodes.values(), *neo_shared_nodes.values()] if e.domain_path})
        print(
            f"  Extracted {total_extracted_chunks} chunks via live qwen3:8b in {timings_sec['stage3_qwen_kg_extraction_and_er']}s "
            f"({round(total_extracted_chunks / max(0.01, timings_sec['stage3_qwen_kg_extraction_and_er']), 2)} chunks/s) | "
            f"Entities: T_ENT={len(neo_ent_nodes)}, __shared__={len(neo_shared_nodes)} | "
            f"Active edges: T_ENT={wiki_kg_rep.active_edges_upserted + okf_kg_rep.active_edges_upserted}, __shared__={shared_kg_rep.active_edges_upserted} | "
            f"DLQ={len(ent_dlq) + len(shared_dlq)} | SHACL={wiki_kg_rep.shacl_conformance_passed} | "
            f"Domains on Neo4j nodes={len(neo_domains_populated)}"
        )

        # ------------------------------------------------------------------
        # Stage 4: Full-Corpus (`1,000+` Chunks) Neural Topic Clustering + Live `qwen3:8b` Summaries
        # ------------------------------------------------------------------
        print(f"\n[Stage 4] Clustering ALL {total_wiki_chunks:,}+ Corpus Chunks & Summarizing Topics with Live `qwen3:8b`...")
        t0 = time.perf_counter()
        cl_ent = await as_principal(
            ent_admin,
            lambda: svc.rebuild_chunk_clusters(
                tenant_id=T_ENT, target_cluster_size=80, summarize_with_llm=True
            ),
        )
        cl_shared = await as_principal(
            plat_admin,
            lambda: svc.rebuild_chunk_clusters(
                tenant_id=SHARED_TENANT_ID, target_cluster_size=80, summarize_with_llm=True
            ),
        )
        disc_res = await as_principal(
            ent_treasury,
            lambda: svc.discover_knowledge(
                T_ENT, "Basel III credit valuation adjustment interest rate swap sovereign liquidity", top_k=8
            ),
        )
        timings_sec["stage4_full_corpus_topic_clustering"] = round(time.perf_counter() - t0, 2)
        print(
            f"  Clustered {cl_ent.chunks_clustered + cl_shared.chunks_clustered:,} chunks into "
            f"{cl_ent.clusters_built + cl_shared.clusters_built} topic clusters "
            f"({cl_ent.llm_summary_calls + cl_shared.llm_summary_calls} qwen3:8b summaries) in "
            f"{timings_sec['stage4_full_corpus_topic_clustering']}s | "
            f"discover KBs={len(disc_res['knowledge_bases'])}"
        )

        # ------------------------------------------------------------------
        # Stage 5: 36-Query Paired Retrieval Benchmark (Vector+BM25 vs 4-Path Hybrid GraphRAG)
        # ------------------------------------------------------------------
        print("\n[Stage 5] Running 36-Query Paired Retrieval Evaluation (Vector+BM25 vs 4-Path Hybrid GraphRAG)...")
        t0 = time.perf_counter()
        vec_full_hits = 0
        rag_full_hits = 0
        vec_frac_scores: list[float] = []
        rag_frac_scores: list[float] = []
        vec_lat_ms: list[float] = []
        rag_lat_ms: list[float] = []
        rag_wins: list[str] = []
        vec_wins_losses_for_rag: list[str] = []
        ties: int = 0
        per_category: dict[str, dict[str, Any]] = {}

        for qid, cat, qtext, groups in EVAL_QUERIES:
            tv0 = time.perf_counter()
            v_chunks = await as_principal(
                ent_admin,
                lambda qt=qtext: svc.search_vector_chunks(
                    ChunkSearchRequest(tenant_id=T_ENT, query=qt, top_k=5)
                ),
            )
            vec_lat_ms.append((time.perf_counter() - tv0) * 1000.0)
            v_blob = "\n".join(c.text for c in v_chunks).lower()
            v_frac, v_all = score_blob_against_groups(v_blob, groups)

            tr0 = time.perf_counter()
            r_resp = await as_principal(
                ent_admin,
                lambda qt=qtext: svc.query_graph_rag(
                    GraphRAGQueryRequest(
                        tenant_id=T_ENT,
                        query=qt,
                        top_k_chunks=5,
                        synthesize_with_llm=False,
                    )
                ),
            )
            rag_lat_ms.append((time.perf_counter() - tr0) * 1000.0)
            r_blob = (
                r_resp.synthesized_answer
                + "\n"
                + "\n".join(c.text for c in r_resp.chunk_contexts[:5])
                + "\n"
                + "\n".join(f"{gf.source_name} {gf.predicate} {gf.target_name}" for gf in r_resp.graph_facts[:12])
            ).lower()
            r_frac, r_all = score_blob_against_groups(r_blob, groups)

            vec_frac_scores.append(v_frac)
            rag_frac_scores.append(r_frac)
            vec_full_hits += int(v_all)
            rag_full_hits += int(r_all)

            cat_bucket = per_category.setdefault(cat, {"n": 0, "vec_all": 0, "rag_all": 0, "vec_frac": [], "rag_frac": []})
            cat_bucket["n"] += 1
            cat_bucket["vec_all"] += int(v_all)
            cat_bucket["rag_all"] += int(r_all)
            cat_bucket["vec_frac"].append(v_frac)
            cat_bucket["rag_frac"].append(r_frac)

            if r_all and not v_all:
                rag_wins.append(f"{qid} ({cat}): {qtext[:72]}")
            elif v_all and not r_all:
                vec_wins_losses_for_rag.append(f"{qid} ({cat}): {qtext[:72]}")
            else:
                ties += 1

        # Also measure 3 live `qwen3:8b` end-to-end synthesized answers (`synthesize_with_llm=True`)
        synth_lat_ms: list[float] = []
        for _, _, sq, _ in EVAL_QUERIES[12:15]:
            ts0 = time.perf_counter()
            s_ans = await as_principal(
                ent_admin,
                lambda qt=sq: svc.query_graph_rag(
                    GraphRAGQueryRequest(tenant_id=T_ENT, query=qt, top_k_chunks=5, synthesize_with_llm=True)
                ),
            )
            assert len(s_ans.synthesized_answer.strip()) > 40
            synth_lat_ms.append((time.perf_counter() - ts0) * 1000.0)

        timings_sec["stage5_paired_36q_evaluation"] = round(time.perf_counter() - t0, 2)
        n_q = len(EVAL_QUERIES)
        vec_ci = wilson_95_ci(vec_full_hits, n_q)
        rag_ci = wilson_95_ci(rag_full_hits, n_q)
        p_val = exact_mcnemar_p(len(vec_wins_losses_for_rag), len(rag_wins))
        print(
            f"  Vector+BM25 All-Target Recall@5 : {vec_full_hits}/{n_q} ({vec_full_hits/n_q:.1%}, 95% CI {vec_ci}) | Mean Concept Recall={statistics.mean(vec_frac_scores):.1%} | p50={statistics.median(vec_lat_ms):.1f}ms\n"
            f"  4-Path GraphRAG All-Target@5    : {rag_full_hits}/{n_q} ({rag_full_hits/n_q:.1%}, 95% CI {rag_ci}) | Mean Concept Recall={statistics.mean(rag_frac_scores):.1%} | p50={statistics.median(rag_lat_ms):.1f}ms\n"
            f"  Paired Discordant               : GraphRAG wins={len(rag_wins)}, GraphRAG losses={len(vec_wins_losses_for_rag)}, ties={ties} (McNemar two-sided p={p_val})\n"
            f"  Live qwen3:8b Synthesis p50     : {statistics.median(synth_lat_ms):.1f}ms"
        )

        # ------------------------------------------------------------------
        # Stage 6: 3-Level Hierarchical `domain_filter` & Cross-Tenant / ABAC Zero-Leakage Checks
        # ------------------------------------------------------------------
        print("\n[Stage 6] Verifying 3-Level Domain Hierarchy (`domain_filter`) & Cross-Tenant ABAC Isolation...")
        cloud_all = await as_principal(
            ent_public,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id=T_ENT,
                    query="Kubernetes container Envoy service mesh Prometheus Grafana observability",
                    domain_filter=["cloud"],
                    top_k=30,
                )
            ),
        )
        cloud_containers = await as_principal(
            ent_public,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(tenant_id=T_ENT, query="service mesh container", domain_filter=["cloud/containers"], top_k=25)
            ),
        )
        cloud_mesh_l3 = await as_principal(
            ent_public,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(tenant_id=T_ENT, query="service mesh proxy", domain_filter=["cloud/containers/service_mesh"], top_k=25)
            ),
        )
        assert {"cloud/containers", "cloud/containers/service_mesh", "cloud/observability"} <= {c.domain_tag for c in cloud_all}
        assert {c.domain_tag for c in cloud_containers} <= {"cloud/containers", "cloud/containers/service_mesh"}
        assert cloud_mesh_l3 and all(c.domain_tag == "cloud/containers/service_mesh" for c in cloud_mesh_l3)

        ent_cloud_all = await as_principal(
            ent_public,
            lambda: svc.search_kg_entities(
                EntitySearchRequest(tenant_id=T_ENT, query="e", domain_filter=["cloud"], top_k=50)
            ),
        )
        ent_cloud_l3 = await as_principal(
            ent_public,
            lambda: svc.search_kg_entities(
                EntitySearchRequest(
                    tenant_id=T_ENT,
                    query="e",
                    domain_filter=["cloud/containers/service_mesh"],
                    top_k=30,
                )
            ),
        )
        assert len(ent_cloud_all) > len(ent_cloud_l3) >= 1
        assert all(e.domain_path == "cloud/containers/service_mesh" for e in ent_cloud_l3)

        # Public caller MUST NOT see secops (`Log4Shell`), treasury (`Credit default swap`), or clinical (`Pharmacokinetics`) chunks!
        pub_probe = await as_principal(
            ent_public,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id=T_ENT,
                    query="Log4Shell Credit default swap Pharmacokinetics ISO/IEC 27001",
                    top_k=15,
                )
            ),
        )
        leaked_domains = {
            c.domain_tag
            for c in pub_probe
            if c.domain_tag in {
                "security/vulnerabilities",
                "finance/treasury",
                "finance/treasury/derivatives",
                "healthcare/clinical_trials",
                "healthcare/pharmacology",
                "compliance/security_standards",
            }
        }
        assert not leaked_domains, f"ABAC leak detected in domains: {leaked_domains}"

        # Partner tenant (`T_PARTNER`, `secops` ACL) MUST see `__shared__` `compliance/security_standards` (`ISO/IEC 27001`),
        # and MUST see ZERO `T_ENT` KBs/chunks!
        partner_hits = await as_principal(
            partner_secops,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id=T_PARTNER,
                    query="ISO/IEC 27001 NIST Cybersecurity Framework Kubernetes nordic-sovereign-fund",
                    top_k=15,
                )
            ),
        )
        assert any("27001" in c.text for c in partner_hits), "Partner tenant failed to read __shared__ secops KB"
        assert all(c.kb_id in set(shared_kb_ids) for c in partner_hits), "Cross-tenant leak from T_ENT into T_PARTNER!"
        print("  3-level domain_filter & 4-group ABAC + cross-tenant __shared__ isolation: 100% PASS (0 leaks)")

        # ------------------------------------------------------------------
        # Stage 7: Large Multi-Subdomain `KB -> OKF` Export (`domain_prefix='finance'`) & Round-Trip Re-Import
        # ------------------------------------------------------------------
        print("\n[Stage 7] Exporting Full `finance` Multi-Subdomain Hierarchy (`KB -> OKF` .zip) & Re-Importing...")
        t0 = time.perf_counter()
        fin_okf_json = await as_principal(
            ent_treasury,
            lambda: svc.export_ontology_okf_bundle(
                tenant_id=T_ENT,
                domain_prefix="finance",
                include_evidence_passages=True,
            ),
        )
        fin_okf_zip = await as_principal(
            ent_treasury,
            lambda: svc.export_ontology_okf_zip(
                tenant_id=T_ENT,
                domain_prefix="finance",
                include_evidence_passages=True,
            ),
        )
        # Re-import into clean tenant `T_RT` without live LLM re-extraction (`auto_build_graph=False` + deterministic extractor)
        det_svc = EnterpriseKGOntologyService(
            vector_store=app_store,
            graph_store=neo,
            embedding_provider=emb,
            canonical_embedding_dim=CANONICAL_DIM,
            use_live_llm=False,
        )
        rt_ingest = await as_principal(
            plat_admin,
            lambda: det_svc.ingest_okf_bundle(
                OKFBundleIngestionRequest(
                    tenant_id=T_RT,
                    kb_id=f"kb_lg_rt_fin_{RUN_ID}",
                    zip_base64=base64.b64encode(fin_okf_zip).decode("ascii"),
                    stage_as_proposal=False,
                    default_acl_groups=["public", "treasury"],
                )
            ),
        )
        timings_sec["stage7_multi_subdomain_okf_roundtrip"] = round(time.perf_counter() - t0, 2)
        assert not rt_ingest.unresolved_links, f"Unresolved links on OKF round-trip: {rt_ingest.unresolved_links}"
        print(
            f"  Exported `finance` tree ({fin_okf_json.file_count} OKF files, {len(fin_okf_zip):,} bytes .zip, "
            f"subdomains={fin_okf_json.domain_paths}) & round-tripped into {T_RT} with 0 unresolved links "
            f"in {timings_sec['stage7_multi_subdomain_okf_roundtrip']}s"
        )

        # ------------------------------------------------------------------
        # Stage 8: Live `qwen3:8b` 4-Dimension KG Quality Scorecard (Reporting All Findings Honestly)
        # ------------------------------------------------------------------
        print("\n[Stage 8] Running 4-Dimension KG Quality Scorecard with Live `qwen3:8b` Faithfulness Judge...")
        t0 = time.perf_counter()
        q_rep = await as_principal(
            ent_admin,
            lambda: svc.audit_kg_quality(
                tenant_id=T_ENT, sample_size_faithfulness=12, use_llm_judge=True
            ),
        )
        timings_sec["stage8_quality_scorecard"] = round(time.perf_counter() - t0, 2)

        total_sec = round(time.perf_counter() - t_suite_start, 2)
        report = {
            "run_id": RUN_ID,
            "code_tree_sha256": code_sha256,
            "ollama_llm_model": OLLAMA_LLM,
            "ollama_embedding_model": OLLAMA_EMB,
            "total_seconds": total_sec,
            "corpus_scale": {
                "top_level_domains": 6,
                "hierarchical_subdomains": 18,
                "max_domain_depth": 3,
                "wikipedia_articles": len(articles),
                "wikipedia_chars": total_chars,
                "wikipedia_chunks_embedded": total_wiki_chunks,
                "okf_bundles_ingested": 4,
                "sqlite_warehouse_tables": sync_wh.tables_crawled,
                "total_kbs_registered": len(ent_wiki_kb_ids) + len(shared_kb_ids) + len(okf_kb_ids) + 2,
                "embed_throughput_chunks_per_sec": embed_rate,
            },
            "ontology_and_kg": {
                "t_ent_tbox_version": ent_tbox.version,
                "t_ent_classes": len(ent_tbox.classes),
                "t_ent_relations": len(ent_tbox.relations),
                "shared_classes": len(shared_tbox.classes),
                "shared_relations": len(shared_tbox.relations),
                "chunks_extracted_with_qwen3_8b": total_extracted_chunks,
                "extraction_chunks_per_sec": round(
                    total_extracted_chunks / max(0.01, timings_sec["stage3_qwen_kg_extraction_and_er"]), 2
                ),
                "dlq_failed_chunks": len(ent_dlq) + len(shared_dlq),
                "t_ent_canonical_entities": len(neo_ent_nodes),
                "shared_canonical_entities": len(neo_shared_nodes),
                "t_ent_active_edges": wiki_kg_rep.active_edges_upserted + okf_kg_rep.active_edges_upserted,
                "shared_active_edges": shared_kg_rep.active_edges_upserted,
                "shacl_conforms": wiki_kg_rep.shacl_conformance_passed,
                "neo4j_distinct_domain_paths": neo_domains_populated,
                "topic_clusters_built": cl_ent.clusters_built + cl_shared.clusters_built,
                "topic_cluster_llm_summaries": cl_ent.llm_summary_calls + cl_shared.llm_summary_calls,
            },
            "paired_retrieval_36q": {
                "queries": n_q,
                "vector_bm25_all_target_hits": vec_full_hits,
                "vector_bm25_all_target_rate": round(vec_full_hits / n_q, 4),
                "vector_bm25_wilson_95_ci": list(vec_ci),
                "vector_bm25_mean_concept_recall": round(statistics.mean(vec_frac_scores), 4),
                "vector_bm25_p50_ms": round(statistics.median(vec_lat_ms), 1),
                "graphrag_all_target_hits": rag_full_hits,
                "graphrag_all_target_rate": round(rag_full_hits / n_q, 4),
                "graphrag_wilson_95_ci": list(rag_ci),
                "graphrag_mean_concept_recall": round(statistics.mean(rag_frac_scores), 4),
                "graphrag_p50_ms": round(statistics.median(rag_lat_ms), 1),
                "live_qwen_synthesis_p50_ms": round(statistics.median(synth_lat_ms), 1),
                "graphrag_wins_count": len(rag_wins),
                "graphrag_losses_count": len(vec_wins_losses_for_rag),
                "ties_count": ties,
                "exact_mcnemar_two_sided_p": p_val,
                "graphrag_wins": rag_wins,
                "graphrag_losses": vec_wins_losses_for_rag,
                "by_category": {
                    k: {
                        "n": b["n"],
                        "vec_all_rate": round(b["vec_all"] / b["n"], 4),
                        "rag_all_rate": round(b["rag_all"] / b["n"], 4),
                        "vec_mean_recall": round(statistics.mean(b["vec_frac"]), 4),
                        "rag_mean_recall": round(statistics.mean(b["rag_frac"]), 4),
                    }
                    for k, b in per_category.items()
                },
            },
            "okf_multi_subdomain_roundtrip": {
                "exported_files": fin_okf_json.file_count,
                "zip_bytes": len(fin_okf_zip),
                "domain_paths": fin_okf_json.domain_paths,
                "reimported_concepts": rt_ingest.concept_files_parsed,
                "reimported_relations": rt_ingest.relationships_resolved,
                "unresolved_links": rt_ingest.unresolved_links,
            },
            "quality_scorecard": {
                "overall_score": q_rep.overall_score,
                "grade": q_rep.grade,
                "faithfulness_judge_mode": q_rep.extraction_er_metrics.faithfulness_judge_mode,
                "sampled_faithfulness_score": q_rep.extraction_er_metrics.sampled_triple_faithfulness_score,
                "schema_utilization_rate": q_rep.tbox_metrics.schema_utilization_rate,
                "zero_extraction_chunk_rate": q_rep.extraction_er_metrics.zero_extraction_chunk_rate,
                "findings": [
                    {"severity": f.severity, "category": f.category, "message": f.message}
                    for f in q_rep.findings
                ],
            },
            "llm_usage": dict(llm.llm_usage),
            "timings_sec": timings_sec,
        }
        print("\n=== LARGE-CORPUS LIVE USABILITY REPORT ===")
        print(json.dumps(report, indent=2))

    finally:
        for skb_id in shared_kb_ids:
            try:
                await as_principal(plat_admin, lambda kid=skb_id: svc.unregister_kb(SHARED_TENANT_ID, kid))
            except Exception:
                pass
        for tid in (T_ENT, T_PARTNER, T_RT):
            try:
                await as_principal(plat_admin, lambda t=tid: svc.purge_tenant(t))
            except Exception:
                pass
        try:
            if sqlite_tmp.exists():
                sqlite_tmp.unlink()
        except Exception:
            pass
        await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
