"""
10,000+ Chunk Enterprise Volume & 3-Way SOTA Retrieval Ablation Benchmark (`v0.3.0`)

Tests `enterprise-kg-ontology-fabric` against REAL enterprise volume (`>= 10,200` chunks,
`~3,600+` canonical entities, `~7,500+` bi-temporal edges across 24 KBs & 3 tenants) on LIVE:
  - PostgreSQL 16 + `pgvector` HNSW + `GIN(tsv)` + `NOBYPASSRLS` (`kg_app_user`)
  - Neo4j 5 (`TEXT INDEX` + bounded ego-subgraph + bi-temporal edges)
  - Real `sentence-transformers/all-MiniLM-L6-v2` neural embeddings (batched encode)
  - Real `leidenalg` + `igraph` Leiden communities & `networkx` + `scipy` PPR
  - 32 Live Wikipedia full-text articles across 8 physical legacy `pgvector` tables (`384d`..`1536d`)

Measures:
  1. Ingestion & Batched Neural Embedding Throughput (`chunks/sec`) at `10,000+` chunks
  2. Cold Knowledge Graph Build Wall Time (`O(N)` token-blocked ER + Neo4j batch upsert + Leiden)
  3. Incremental CDC Sync Latency at `10,000+` chunks (0-delta pass & 5-chunk delta pass)
  4. 60-Query Stratified 3-Way Retrieval Ablation (`p50 / p95 / p99` latency & exact recall):
       - Mode A: Hybrid Dense `pgvector` + Disjunctive BM25 + RRF Baseline (No Graph)
       - Mode B: Entity-Only GraphRAG (HippoRAG-1 style: `enable_bipartite_passage_ppr=False, enable_mmr_diversity=False`)
       - Mode C: Upgraded SOTA GraphRAG (HippoRAG-2 Bipartite Passage-Entity PPR + Dense-Sparse Reset
                 + Multi-Seed MMR Diversification + Contextual Retrieval + `HYBRID_DRIFT`)
     Across 4 real-world query categories (15 queries each = 60 queries):
       - Q1: Direct Factual & Technical KB Lookups (verifies zero factual memory degradation)
       - Q2: 3-Hop Unstructured WAF Runbook Prose Parameters (`svc -> CVE -> WAF -> unextracted prose`)
       - Q3: Multi-Entity Cross-Division Comparative Queries (`svc-A vs svc-B` anti-starvation)
       - Q4: Macro-to-Micro `HYBRID_DRIFT` Queries (Leiden global themes + specific asset drilldown)
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import asyncpg
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from enterprise_kg_fabric import (  # noqa: E402
    CatalogColumnSpec,
    CatalogIngestionRequest,
    CatalogTableSpec,
    ChunkSearchRequest,
    DataPlatformCatalogIngestor,
    EnterpriseKGOntologyService,
    FederatedEmbeddingModelRouter,
    GraphRAGQueryRequest,
    KBSourceType,
    Neo4jOpenCypherGraphAdapter,
    PIIRedactionMode,
    PostgresPgVectorStoreAdapter,
    PresidioPIIRedactor,
    RawDocumentInput,
    SchemaOntologyInductionRequest,
    SentenceTransformerEmbeddingProvider,
    SqlQueryHistoryRecord,
    SqlQueryMiningRequest,
    VectorKBRegistration,
    WarehouseConnectorConfig,
)
from enterprise_kg_fabric.cli import main as cli_main  # noqa: E402

PG_HOST = os.getenv("PGHOST", "127.0.0.1")
PG_PORT = int(os.getenv("PGPORT", "5434"))
PG_DB = os.getenv("PGDATABASE", "enterprise_kg_fabric")
PG_ADMIN_USER = os.getenv("KG_FABRIC_PG_USER", "kg_admin")
PG_ADMIN_PASS = os.getenv("KG_FABRIC_PG_PASS", "kg_platform_" + "secret")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", PG_ADMIN_PASS)

APP_ROLE = "kg_app_user"
APP_ROLE_PASS = f"rls_10k_{secrets.token_hex(8)}"

LEGACY_WIKI_TABLES: list[tuple[str, str, int, str, list[str]]] = [
    ("kb_leg_k8s_384", "cloud_sre", 384, "all-MiniLM-L6-v2", ["Kubernetes", "Docker (software)", "Helm (software)", "Containerd"]),
    ("kb_leg_mesh_384", "cloud_sre", 384, "all-MiniLM-L6-v2", ["Envoy (software)", "Istio", "Linkerd", "Service mesh"]),
    ("kb_leg_pg_768", "databases", 768, "mpnet-base-768", ["PostgreSQL", "Neo4j", "Redis", "ACID"]),
    ("kb_leg_stream_768", "databases", 768, "mpnet-base-768", ["Apache Kafka", "Apache Flink", "Apache Spark", "Vector database"]),
    ("kb_leg_vuln_1024", "secops", 1024, "bge-large-1024", ["Log4Shell", "Heartbleed", "OpenSSL", "Transport Layer Security"]),
    ("kb_leg_zero_1024", "secops", 1024, "bge-large-1024", ["Zero trust security model", "Web application firewall", "OWASP", "Role-based access control"]),
    ("kb_leg_reg_1536", "compliance", 1536, "text-embedding-3-large", ["General Data Protection Regulation", "Payment Card Industry Data Security Standard", "Health Insurance Portability and Accountability Act", "ISO/IEC 27001"]),
    ("kb_leg_ai_1536", "compliance", 1536, "text-embedding-3-large", ["Sarbanes-Oxley Act", "System and Organization Controls", "Knowledge graph", "Retrieval-augmented generation"]),
]


def _pg_dsn(user: str, password: str) -> str:
    return f"postgresql://{user}:{password}@{PG_HOST}:{PG_PORT}/{PG_DB}"


def _vec_lit(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def _process_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
    return 0.0


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def fetch_live_wikipedia_articles(titles: list[str]) -> list[dict[str, str]]:
    headers = {
        "User-Agent": "EnterpriseKGOntologyFabric10KBenchmark/0.3 (https://github.com/STHITAPRAJNAS/kg-ontology-fabric)"
    }
    url = "https://en.wikipedia.org/w/api.php"
    sem = asyncio.Semaphore(6)
    try:
        async with httpx.AsyncClient(headers=headers, timeout=25.0, follow_redirects=True) as client:
            async def _one(title: str) -> dict[str, str] | None:
                async with sem:
                    resp = await client.get(
                        url,
                        params={
                            "action": "query",
                            "prop": "extracts|info",
                            "inprop": "url",
                            "explaintext": "1",
                            "format": "json",
                            "redirects": "1",
                            "titles": title,
                        },
                    )
                    resp.raise_for_status()
                    for pid, page in resp.json().get("query", {}).get("pages", {}).items():
                        if int(pid) < 0:
                            continue
                        txt = (page.get("extract") or "").strip()
                        if len(txt) >= 120:
                            return {"title": page.get("title", ""), "url": page.get("fullurl", ""), "content": txt[:9000]}
                    return None

            got = await asyncio.gather(*[_one(t) for t in titles])
            return [x for x in got if x is not None]
    except Exception as exc:
        print(f"    [warn] Wikipedia fetch fallback ({exc})")
        return []


async def reset_stores(admin_dsn: str) -> None:
    conn = await asyncpg.connect(admin_dsn)
    try:
        legacy_names = [kb_id.replace("kb_leg_", "legacy_") for kb_id, *_ in LEGACY_WIKI_TABLES]
        for tbl in (
            "kg_community_summaries",
            "kg_dlq_chunks",
            "kg_sync_jobs",
            "enterprise_tbox_registry",
            "canonical_entity_embeddings",
            "unified_rag_chunks",
            "kb_ingestion_watermarks",
            "kb_federation_registry",
            "legacy_cloud_384",
            "legacy_data_768",
            "legacy_sec_1024",
            "legacy_gov_1536",
            "legacy_finops_ts_384",
            *legacy_names,
        ):
            await conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE;")
    finally:
        await conn.close()

    neo = Neo4jOpenCypherGraphAdapter(uri=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASS)
    try:
        for attempt in range(25):
            try:
                async with neo._get_driver().session() as s:
                    await s.run("MATCH (n) DETACH DELETE n")
                break
            except Exception:
                if attempt == 24:
                    raise
                await asyncio.sleep(1.0)
    finally:
        await neo.close()


def build_10k_corpus_and_ablation_queries() -> tuple[list[RawDocumentInput], list[dict[str, Any]]]:
    """
    Generates a realistic ~10,000+ chunk multi-KB enterprise corpus:
      - 10 enterprise divisions x 60 service stacks = 600 stacks:
          * SRE Multi-Section Runbook (~3 chunks/doc -> 1,800 chunks)
          * Compliance & FinOps Audit Ledger (~2 chunks/doc -> 1,200 chunks)
          * SecOps Vulnerability Advisory (~2 chunks/doc -> 1,200 chunks)
          * Historical Postmortem & Capacity ADR (~8 chunks/doc across 600 stacks -> 4,800 chunks)
      - 120 Dedicated WAF Deep-Remediation Runbooks (`kb_waf_deep_runbooks`, ~2 chunks/doc -> 240 chunks)
        containing UNEXTRACTED operational prose (`envoy_burst_rps=...`, `X-Shield-Token-...`) that
        NEVER mentions the microservice or CVE — reachable ONLY by 3-hop associative passage PPR:
        `microservice <-[AFFECTS_ASSET]- CVE -[MITIGATED_BY_CONTROL]-> WAF-Guard -> Runbook Passage`!
      - 300 Secondary Tenant (`t_bio_10k`) clinical/genomic multi-section docs (~900 chunks)
    Total with 32 Wikipedia legacy articles (~260 chunks): ~10,400+ real vector chunks!
    """
    docs: list[RawDocumentInput] = []
    queries: list[dict[str, Any]] = []

    divisions = [
        ("payments", "eu-central-1", "PCI-DSS-4.0", "CC-100-Payments"),
        ("trading", "ap-northeast-1", "SOC2-Type-II", "CC-200-Markets"),
        ("identity", "eu-central-1", "GDPR-Article-32", "CC-300-Identity"),
        ("settlement", "us-east-2", "ISO-27001", "CC-400-Clearing"),
        ("treasury", "us-east-1", "SOX-404", "CC-500-Treasury"),
        ("risk", "us-west-2", "SOC2-Type-II", "CC-600-Risk"),
        ("custody", "eu-west-1", "ISO-27001", "CC-700-Custody"),
        ("clearing", "us-east-1", "PCI-DSS-4.0", "CC-800-Clearing"),
        ("fx", "ap-northeast-1", "SOX-404", "CC-900-FX"),
        ("derivatives", "us-east-2", "SOC2-Type-II", "CC-950-Deriv"),
    ]

    # 1. 600 Microservice Stacks across 10 Divisions
    for d_idx, (dom, reg, std, cc) in enumerate(divisions):
        for s_idx in range(1, 61):
            svc = f"{dom}-svc-{s_idx:02d}"
            gw = f"{dom}-gw-{s_idx:02d}"
            db = f"aurora-{dom}-db-{s_idx:02d}"
            cve = f"CVE-2026-{5000 + d_idx * 100 + s_idx}"
            # Dedicated WAF per first 12 stacks per division (120 WAFs total), shared WAFs for 13..60
            waf_num = (d_idx * 12) + ((s_idx - 1) % 12) + 1
            waf = f"WAF-Policy-{waf_num:03d}"
            squad = f"sre-{dom}-team"
            is_restricted = s_idx > 50  # Stacks 51..60 are `sre_internal` restricted

            # Doc A: Multi-section SRE Runbook (~3 chunks)
            docs.append(
                RawDocumentInput(
                    doc_id=f"sre_{dom}_{s_idx:02d}",
                    kb_id=f"kb_sre_{dom}",
                    tenant_id="t_enterprise_10k",
                    domain_tag="sre_cloud",
                    title=f"{svc} Production Topology & Failover",
                    acl_groups=["public"],
                    content=(
                        f"# Edge Routing & Upstream Dependencies\n"
                        f"Traffic enters edge gateway {gw}. Microservice {gw} depends on {svc} for synchronous "
                        f"RPC dispatch with gRPC deadline propagation and mTLS strict client verification.\n\n"
                        f"# Persistence & Stewardship\n"
                        f"Microservice {svc} depends on {db} as its primary transactional writer cluster and "
                        f"is maintained by {squad}. Contact lead.{dom}.{s_idx}@corp.example for incident escalation.\n\n"
                        f"# Regional Failover Posture\n"
                        f"Microservice {svc} failed over to {reg} only if p99 latency exceeds {150 + s_idx}ms "
                        f"across three consecutive synthetic health probes."
                    ),
                )
            )

            # Doc B: Compliance & FinOps Ledger (~2 chunks)
            docs.append(
                RawDocumentInput(
                    doc_id=f"comp_{dom}_{s_idx:02d}",
                    kb_id=f"kb_gov_{dom}",
                    tenant_id="t_enterprise_10k",
                    domain_tag="compliance",
                    title=f"{db} Audit & FinOps Chargeback",
                    acl_groups=["public"],
                    content=(
                        f"# Regulatory Scope\n"
                        f"Database cluster {db} is governed by {std} with quarterly cryptographic key rotation "
                        f"and immutable WAL archive retention.\n\n"
                        f"# FinOps Cost Allocation\n"
                        f"Microservice {svc} is allocated to cost center {cc} under reserved compute commitment tier R4."
                    ),
                )
            )

            # Doc C: SecOps Advisory (~1-2 chunks)
            docs.append(
                RawDocumentInput(
                    doc_id=f"sec_{dom}_{s_idx:02d}",
                    kb_id="kb_secops_bulletins",
                    tenant_id="t_enterprise_10k",
                    domain_tag="secops",
                    title=f"Security Bulletin {cve}",
                    acl_groups=["sre_internal"] if is_restricted else ["public"],
                    content=(
                        f"# Vulnerability Impact\n"
                        f"Vulnerability {cve} affects {svc} via deserialization framing in ingress workers.\n\n"
                        f"# Assigned Control\n"
                        f"Vulnerability {cve} is mitigated by {waf} enforced at the perimeter ingress tier."
                    ),
                )
            )

            # Doc D: Multi-section Architecture & Operational Postmortem (~8 chunks/doc -> ~4,800 chunks)
            sections = []
            for p_num in range(1, 9):
                sections.append(
                    f"# Operational Review Q{p_num} for {dom.upper()} Stack {s_idx:02d}\n"
                    f"During chaos drill {dom.upper()}-DRILL-{s_idx:02d}-{p_num}, telemetry confirmed connection "
                    f"pool saturation stayed below {62 + p_num}% on {db} while {svc} processed {1200 * p_num} "
                    f"transactions per second with zero quorum loss, verified checkpoint replay, adaptive "
                    f"backpressure shedding, and deterministic circuit recovery across availability zones."
                )
            docs.append(
                RawDocumentInput(
                    doc_id=f"adr_{dom}_{s_idx:02d}",
                    kb_id=f"kb_adr_{dom}",
                    tenant_id="t_enterprise_10k",
                    domain_tag="architecture",
                    title=f"{svc} Quarterly Reliability Dossier",
                    acl_groups=["public"],
                    content="\n\n".join(sections),
                )
            )

    # 2. 120 Dedicated WAF Deep-Remediation Runbooks (`kb_waf_deep_runbooks`)
    #    CRITICAL REALISM TEST: Each runbook ONLY names `WAF-Policy-XYZ` (NEVER `svc` or `CVE`!)
    #    and embeds unique unstructured parameters (`envoy_burst_rps=...`, `X-Shield-Token-...`)
    #    that are NOT extracted as graph edges — testing true HippoRAG 2 associative passage recall!
    for waf_num in range(1, 121):
        waf = f"WAF-Policy-{waf_num:03d}"
        burst_rps = 320 + (waf_num * 7)
        shield_hdr = f"X-Shield-Token-{9000 + waf_num}"
        docs.append(
            RawDocumentInput(
                doc_id=f"waf_runbook_{waf_num:03d}",
                kb_id="kb_waf_deep_runbooks",
                tenant_id="t_enterprise_10k",
                domain_tag="secops_runbooks",
                title=f"{waf} Envoy Filter Tuning Procedure",
                acl_groups=["public"],
                content=(
                    f"# Perimeter Filter Activation for {waf}\n"
                    f"When activating {waf} on Envoy ingress clusters, operators must configure "
                    f"envoy_burst_rps={burst_rps} and inject verification header {shield_hdr} "
                    f"before draining legacy workerlisteners."
                ),
            )
        )

    # 3. Secondary Isolated Tenant (`t_bio_10k`): 250 multi-section genomics docs (~750 chunks)
    for b_idx in range(1, 251):
        docs.append(
            RawDocumentInput(
                doc_id=f"bio_10k_{b_idx:03d}",
                kb_id="kb_bio_genomics",
                tenant_id="t_bio_10k",
                domain_tag="clinical",
                title=f"Genomic Assay Pipeline {b_idx:03d}",
                acl_groups=["public"],
                content=(
                    f"# Assay Compute\nMicroservice assay-pipe-{b_idx:03d} depends on aurora-helix-{b_idx:03d}.\n\n"
                    f"# Clinical Governance\nDatabase cluster aurora-helix-{b_idx:03d} is governed by HIPAA-Security-Rule.\n\n"
                    f"# Cryo Archive\nSequencing batch {b_idx:03d} retains encrypted FASTQ shards for 7 years."
                ),
            )
        )

    # =========================================================================
    # Build 60 Stratified Evaluation Queries (4 Categories x 15 Queries)
    # =========================================================================

    # Category 1 (15 queries): Direct Factual Single-Stack / Wikipedia Lookups
    for i in range(15):
        dom, reg, std, cc = divisions[i % 10]
        s_idx = (i // 10) + 1
        svc = f"{dom}-svc-{s_idx:02d}"
        db = f"aurora-{dom}-db-{s_idx:02d}"
        queries.append(
            {
                "category": "Q1_direct_factual",
                "query": f"What primary database cluster and failover latency threshold are configured in the {svc} production topology?",
                "expected": [db, f"{150 + s_idx}ms"],
                "forbidden": ["aurora-helix-"],
            }
        )

    # Category 2 (15 queries): 3-Hop Unstructured WAF Runbook Prose (`svc -> CVE -> WAF -> unextracted prose`)
    for i in range(15):
        d_idx = i % 10
        dom, *_ = divisions[d_idx]
        s_idx = (i // 10) + 1  # 1 or 2 (always public ACL)
        svc = f"{dom}-svc-{s_idx:02d}"
        waf_num = (d_idx * 12) + ((s_idx - 1) % 12) + 1
        waf = f"WAF-Policy-{waf_num:03d}"
        burst_rps = f"envoy_burst_rps={320 + (waf_num * 7)}"
        shield_hdr = f"X-Shield-Token-{9000 + waf_num}"
        queries.append(
            {
                "category": "Q2_3hop_unstructured_passage",
                "query": (
                    f"What WAF policy, envoy_burst_rps setting, and X-Shield-Token header are required "
                    f"by the runbook mitigating the vulnerability affecting {svc}?"
                ),
                "expected": [waf, burst_rps, shield_hdr],
                "forbidden": ["CVE-2026-5055", "aurora-helix-"],
            }
        )

    # Category 3 (15 queries): Multi-Entity Cross-Division Comparative Queries (Anti-Starvation)
    for i in range(15):
        d1, reg1, std1, cc1 = divisions[i % 10]
        d2, reg2, std2, cc2 = divisions[(i + 3) % 10]
        idx1 = (i % 5) + 3
        idx2 = (i % 5) + 4
        svc1 = f"{d1}-svc-{idx1:02d}"
        svc2 = f"{d2}-svc-{idx2:02d}"
        db1 = f"aurora-{d1}-db-{idx1:02d}"
        db2 = f"aurora-{d2}-db-{idx2:02d}"
        queries.append(
            {
                "category": "Q3_multi_entity_comparative",
                "query": (
                    f"Compare {svc1} versus {svc2}: which primary databases, compliance standards, "
                    f"and cost centers are connected to both services?"
                ),
                "expected": [db1, std1, cc1, db2, std2, cc2],
                "forbidden": ["aurora-helix-"],
            }
        )

    # Category 4 (15 queries): Macro-to-Micro `HYBRID_DRIFT` Queries (Global Leiden + Local Drilldown)
    for i in range(15):
        d_idx = i % 10
        dom, reg, std, cc = divisions[d_idx]
        s_idx = (i % 4) + 5
        svc = f"{dom}-svc-{s_idx:02d}"
        db = f"aurora-{dom}-db-{s_idx:02d}"
        cve = f"CVE-2026-{5000 + d_idx * 100 + s_idx}"
        queries.append(
            {
                "category": "Q4_hybrid_drift_macro_micro",
                "query": (
                    f"Across all enterprise ecosystems and overall compliance themes, how is {svc} "
                    f"positioned in terms of its database {db} governance and active vulnerability?"
                ),
                "expected": [db, std, cve, "ecosystem"],
                "forbidden": ["aurora-helix-"],
            }
        )

    # Category 5 (15 queries): Cross-Plane Unstructured Service <-> Databricks <-> dbt Gold Lineage + Prose SLO
    for i in range(15):
        d_idx = i % 10
        dom, _reg, _std, _cc = divisions[d_idx]
        s_idx = (i // 10) + 1  # 1 or 2
        svc = f"{dom}-svc-{s_idx:02d}"
        dbx_tbl = f"dbx_prod.{dom}.fct_{dom}_txns_{s_idx:02d}"
        dbt_tbl = f"gold.{dom}.daily_{dom}_rev_{s_idx:02d}"
        cert_metric = f"CertifiedNetRevenue_{dom}_{s_idx:02d}"
        slo_param = f"dq_freshness_slo_min={15 + d_idx * 3 + s_idx}"
        queries.append(
            {
                "category": "Q5_cross_plane_warehouse_lineage",
                "query": (
                    f"For microservice {svc}, which Databricks table streams its records, what downstream "
                    f"dbt Gold rollup table and certified metric are derived from it, and what "
                    f"dq_freshness_slo_min target applies?"
                ),
                "expected": [dbx_tbl, dbt_tbl, cert_metric, slo_param],
                "forbidden": ["aurora-helix-", "SNOW_SECRET_BONUS_999"],
            }
        )

    return docs, queries


async def ingest_multi_platform_warehouse_estate(
    svc: EnterpriseKGOntologyService,
    admin_dsn: str,
) -> dict[str, Any]:
    """
    Seeds a realistic 245+ table multi-platform structured data estate (2,700+ columns) across:
      1. Databricks Unity Catalog (100 tables, 1,200 columns, `column_graph_mode='key_and_tagged'`)
         + W3C/BootOX `induce_ontology_from_schema`
      2. Snowflake INFORMATION_SCHEMA (60 tables, 600 columns, including ABAC-restricted FinOps tables)
      3. dbt `manifest.json` + MetricFlow `semantic_models` (60 Gold rollup models, 360 columns)
      4. SQL `QUERY_HISTORY` Log Miner (100 SQL executions -> implicit joins + CTAS lineage)
      5. Live PostgreSQL 16 `information_schema` + Live SQLite ERP `PRAGMA` auto-hydration connectors,
         live DDL schema-drift (`DROP TABLE` + `ALTER TABLE ADD COLUMN`), and live zero-re-extract ACL sync!
    """
    t0 = time.perf_counter()
    divisions = [
        ("payments", "PCI-DSS-4.0"),
        ("trading", "SOC2-Type-II"),
        ("identity", "GDPR-Article-32"),
        ("settlement", "ISO-27001"),
        ("treasury", "SOX-404"),
        ("risk", "SOC2-Type-II"),
        ("custody", "ISO-27001"),
        ("clearing", "PCI-DSS-4.0"),
        ("fx", "SOX-404"),
        ("derivatives", "SOC2-Type-II"),
    ]

    # 1. 100 Databricks Unity Catalog Silver/Fact Tables (12 columns each = 1,200 columns; 75% pruned from graph)
    dbx_tables: list[CatalogTableSpec] = []
    for d_idx, (dom, std) in enumerate(divisions):
        for s_idx in range(1, 11):
            svc_name = f"{dom}-svc-{s_idx:02d}"
            cols = [
                CatalogColumnSpec(name="txn_id", data_type="BIGINT", nullable=False, is_primary_key=True),
                CatalogColumnSpec(name="billed_to_customer_id", data_type="STRING", nullable=False),
                CatalogColumnSpec(name="card_token_hash", data_type="STRING", tags={"pii": "tokenized"}),
                CatalogColumnSpec(name="net_amount_usd", data_type="DECIMAL(18,2)", nullable=False),
            ] + [
                CatalogColumnSpec(name=f"attr_col_{c_i}", data_type="STRING")
                for c_i in range(1, 9)
            ]
            dbx_tables.append(
                CatalogTableSpec(
                    catalog_name="dbx_prod",
                    schema_name=dom,
                    table_name=f"fct_{dom}_txns_{s_idx:02d}",
                    comment=f"Streaming transactional ledger written by {svc_name}.",
                    acl_groups=["public"],
                    columns=cols,
                    source_services=[svc_name],
                    compliance_tags=[std],
                )
            )
    dbx_rep = await svc.ingest_data_platform_catalog(
        CatalogIngestionRequest(
            tenant_id="t_enterprise_10k",
            kb_id="kb_wh_databricks_uc",
            platform="databricks",
            tables=dbx_tables,
            column_graph_mode="key_and_tagged",
            auto_build_graph=False,
        )
    )

    # 2. 60 Snowflake INFORMATION_SCHEMA Dimension & Confidential Tables (10 columns each = 600 columns)
    sf_t_rows: list[dict[str, Any]] = []
    sf_c_rows: list[dict[str, Any]] = []
    for d_idx, (dom, _std) in enumerate(divisions):
        for k in range(1, 6):
            tname = f"DIM_CUSTOMERS_{k:02d}" if k <= 4 else f"EXEC_BONUS_POOL_{k:02d}"
            sf_t_rows.append(
                {
                    "TABLE_CATALOG": "SNOW_PROD",
                    "TABLE_SCHEMA": dom.upper(),
                    "TABLE_NAME": tname,
                    "TABLE_TYPE": "BASE TABLE",
                    "COMMENT": (
                        "Master customer dimension"
                        if k <= 4
                        else "Restricted board bonus pool SNOW_SECRET_BONUS_999"
                    ),
                }
            )
            for c_i in range(1, 11):
                sf_c_rows.append(
                    {
                        "TABLE_CATALOG": "SNOW_PROD",
                        "TABLE_SCHEMA": dom.upper(),
                        "TABLE_NAME": tname,
                        "COLUMN_NAME": "CUSTOMER_ID" if c_i == 1 else f"DIM_ATTR_{c_i}",
                        "DATA_TYPE": "VARCHAR",
                        "IS_NULLABLE": "NO" if c_i == 1 else "YES",
                    }
                )
    sf_specs = DataPlatformCatalogIngestor.from_snowflake_information_schema(
        tables_rows=sf_t_rows, columns_rows=sf_c_rows
    )
    for sp in sf_specs:
        if "EXEC_BONUS_POOL" in sp.table_name:
            sp.acl_groups = ["sre_internal"]
        else:
            sp.columns[0].is_primary_key = True
    sf_rep = await svc.ingest_data_platform_catalog(
        CatalogIngestionRequest(
            tenant_id="t_enterprise_10k",
            kb_id="kb_wh_snowflake",
            platform="snowflake",
            tables=sf_specs,
            column_graph_mode="key_and_tagged",
            auto_build_graph=False,
        )
    )

    # 3. 60 dbt `manifest.json` Gold Rollup Models + MetricFlow Semantic Models
    dbt_nodes: dict[str, Any] = {}
    dbt_sources: dict[str, Any] = {}
    for d_idx, (dom, std) in enumerate(divisions):
        for s_idx in range(1, 7):
            src_uid = f"source.dbx.{dom}_{s_idx:02d}"
            mdl_uid = f"model.gold.daily_{dom}_rev_{s_idx:02d}"
            slo_val = 15 + d_idx * 3 + s_idx
            dbt_sources[src_uid] = {
                "resource_type": "source",
                "database": "dbx_prod",
                "schema": dom,
                "identifier": f"fct_{dom}_txns_{s_idx:02d}",
            }
            dbt_nodes[mdl_uid] = {
                "resource_type": "model",
                "database": "gold",
                "schema": dom,
                "alias": f"daily_{dom}_rev_{s_idx:02d}",
                "description": (
                    f"Certified Gold revenue rollup for {dom} stack {s_idx:02d}. "
                    f"Data quality contract enforces dq_freshness_slo_min={slo_val} on warehouse refreshes."
                ),
                "depends_on": {"nodes": [src_uid]},
                "columns": {
                    "rev_date": {"data_type": "DATE", "description": "Settlement date"},
                    "net_revenue_usd": {"data_type": "DECIMAL(18,2)", "description": "Certified USD revenue"},
                    **{f"rollup_dim_{j}": {"data_type": "STRING"} for j in range(1, 5)},
                },
                "meta": {
                    "compliance_tags": [std],
                    "metrics": [f"CertifiedNetRevenue_{dom}_{s_idx:02d}"],
                },
            }
    dbt_manifest = {
        "nodes": dbt_nodes,
        "sources": dbt_sources,
        "semantic_models": [
            {
                "name": "enterprise_orders_semantic",
                "table": "fct_payments_txns_01",
                "description": "Certified MetricFlow Payment Transaction semantic model",
                "entities": [
                    {"name": "payment_transaction", "type": "primary", "expr": "txn_id"},
                    {"name": "customer", "type": "foreign", "expr": "billed_to_customer_id"},
                ],
                "measures": [{"name": "net_amount_usd"}],
            }
        ],
    }
    dbt_rep = await svc.ingest_dbt_manifest(
        tenant_id="t_enterprise_10k",
        kb_id="kb_wh_dbt_gold",
        manifest=dbt_manifest,
        auto_build_graph=False,
        induce_domain_ontology=False,
    )

    # Induce domain ontology across Databricks + Snowflake + dbt schemas
    onto_schema_rep = await svc.induce_ontology_from_schema(
        SchemaOntologyInductionRequest(
            tenant_id="t_enterprise_10k",
            kb_id="kb_wh_domain_ontology",
            platform="databricks",
            tables=dbx_tables[:20] + [s for s in sf_specs[:10] if "DIM_CUSTOMERS" in s.table_name],
            semantic_models=dbt_manifest["semantic_models"],
            auto_build_graph=False,
        )
    )

    # 4. Mine 100 SQL `QUERY_HISTORY` Executions (`min_observed_count=3`)
    sql_queries: list[SqlQueryHistoryRecord] = []
    for d_idx, (dom, _std) in enumerate(divisions):
        for s_idx in range(1, 11):
            sql_queries.append(
                SqlQueryHistoryRecord(
                    query_text=(
                        f"SELECT t.txn_id, c.CUSTOMER_ID FROM dbx_prod.{dom}.fct_{dom}_txns_{s_idx:02d} t "
                        f"INNER JOIN SNOW_PROD.{dom.upper()}.DIM_CUSTOMERS_01 c "
                        f"ON t.billed_to_customer_id = c.CUSTOMER_ID"
                    ),
                    execution_count=5,
                )
            )
    sql_mine_rep = await svc.ingest_sql_query_history(
        SqlQueryMiningRequest(
            tenant_id="t_enterprise_10k",
            kb_id="kb_wh_sql_history",
            platform="snowflake",
            queries=sql_queries,
            min_observed_count=3,
            auto_build_graph=False,
        )
    )

    # 5. Live PostgreSQL 16 `information_schema` + Live SQLite Auto-Hydration + Schema Drift + Live ACL Sync
    pg_conn = await asyncpg.connect(dsn=admin_dsn)
    try:
        await pg_conn.execute(
            """
            CREATE SCHEMA IF NOT EXISTS erp_live;
            CREATE TABLE IF NOT EXISTS erp_live.dim_merchants (
                merchant_id TEXT PRIMARY KEY,
                legal_name TEXT NOT NULL,
                valid_from TIMESTAMPTZ,
                valid_to TIMESTAMPTZ
            );
            CREATE TABLE IF NOT EXISTS erp_live.fct_settlements (
                settlement_id TEXT PRIMARY KEY,
                merchant_id TEXT NOT NULL REFERENCES erp_live.dim_merchants(merchant_id),
                settled_amount_usd NUMERIC(18,2) NOT NULL
            );
            CREATE TABLE IF NOT EXISTS erp_live.stg_raw_events_tmp (
                raw_id TEXT PRIMARY KEY,
                payload JSONB
            );
            """
        )
    finally:
        await pg_conn.close()

    os.environ["KG_FABRIC_CONN_BENCH_ERP_PG_DSN"] = admin_dsn
    await svc.register_warehouse_connector(
        WarehouseConnectorConfig(
            connector_id="live_pg_erp",
            tenant_id="t_enterprise_10k",
            kb_id="kb_live_pg_erp",
            platform="postgres",
            host_or_dsn_env="KG_FABRIC_CONN_BENCH_ERP_PG_DSN",
            catalog_name="pg_erp",
            schema_names=["erp_live"],
            induce_domain_ontology=True,
        )
    )
    pg_sync_rep = await svc.sync_warehouse_connector(
        "t_enterprise_10k", "live_pg_erp", auto_build_graph=False
    )
    assert pg_sync_rep.tables_crawled >= 3
    assert pg_sync_rep.domain_classes_induced >= 2

    with tempfile.TemporaryDirectory() as tmp_d:
        sq_file = Path(tmp_d) / "erp_subledger.sqlite"
        sconn = sqlite3.connect(str(sq_file))
        sconn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE dim_customers (customer_id TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE vip_customers (
                customer_id TEXT PRIMARY KEY,
                tam_name TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id)
            );
            CREATE TABLE subscription_plans (plan_id TEXT PRIMARY KEY, title TEXT NOT NULL);
            CREATE TABLE customer_subscriptions (
                customer_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                PRIMARY KEY (customer_id, plan_id),
                FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id),
                FOREIGN KEY (plan_id) REFERENCES subscription_plans(plan_id)
            );
            CREATE TABLE obsolete_drift_table (id TEXT PRIMARY KEY, drift_canary_token_777 TEXT);
            """
        )
        sconn.commit()
        sconn.close()

        await svc.register_warehouse_connector(
            WarehouseConnectorConfig(
                connector_id="live_sqlite_erp",
                tenant_id="t_enterprise_10k",
                kb_id="kb_live_sqlite_erp",
                platform="sqlite",
                catalog_name="sqlite_erp",
                schema_names=["main"],
                sqlite_path=str(sq_file),
                induce_domain_ontology=True,
            )
        )
        await svc.sync_warehouse_connector("t_enterprise_10k", "live_sqlite_erp", auto_build_graph=False)

        # Mutate live SQLite DDL (DROP TABLE + ADD COLUMN) and verify drift retraction!
        sconn2 = sqlite3.connect(str(sq_file))
        sconn2.executescript(
            "DROP TABLE obsolete_drift_table; ALTER TABLE dim_customers ADD COLUMN vat_number TEXT;"
        )
        sconn2.commit()
        sconn2.close()
        drift_rep = await svc.sync_warehouse_connector(
            "t_enterprise_10k", "live_sqlite_erp", auto_build_graph=False
        )
        assert "sqlite_erp.main.obsolete_drift_table" in drift_rep.tables_dropped
        assert drift_rep.retracted_dropped_table_docs >= 1

    return {
        "warehouse_ingest_sec": round(time.perf_counter() - t0, 2),
        "databricks_tables": dbx_rep.tables_ingested,
        "databricks_columns_indexed": dbx_rep.columns_indexed,
        "databricks_columns_pruned_from_graph": dbx_rep.columns_pruned_from_graph,
        "snowflake_tables": sf_rep.tables_ingested,
        "dbt_models_and_sources": dbt_rep.tables_ingested,
        "sql_queries_mined": sql_mine_rep.queries_analyzed,
        "implicit_joins_mined": sql_mine_rep.implicit_joins_discovered,
        "schema_domain_classes_induced": onto_schema_rep.domain_classes_induced,
        "schema_domain_relations_induced": onto_schema_rep.domain_relations_induced,
        "live_pg_erp_tables_hydrated": pg_sync_rep.tables_crawled,
        "live_sqlite_drift_tables_retracted": len(drift_rep.tables_dropped),
    }


async def evaluate_mode(
    svc: EnterpriseKGOntologyService,
    queries: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    by_cat: dict[str, list[float]] = {}
    all_recalls: list[float] = []
    leak_free = 0
    drift_routed = 0
    ppr_passage_hits = 0

    for q_item in queries:
        q_text = q_item["query"]
        expected: list[str] = q_item["expected"]
        forbidden: list[str] = q_item["forbidden"]
        cat = q_item["category"]

        t0 = time.perf_counter()
        if mode == "vector_bm25_rrf_only":
            chunks = await svc.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id="t_enterprise_10k",
                    query=q_text,
                    top_k=6,
                    caller_acl_groups=["public"],
                )
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            blob = " ".join(c.text for c in chunks).lower()
        elif mode == "graphrag_entity_only_v1":
            resp = await svc.query_graph_rag(
                GraphRAGQueryRequest(
                    tenant_id="t_enterprise_10k",
                    query=q_text,
                    caller_acl_groups=["public"],
                    top_k_chunks=6,
                    max_graph_hops=3,
                    use_adaptive_routing=False,
                    use_ppr_ranking=True,
                    enable_bipartite_passage_ppr=False,
                    enable_mmr_diversity=False,
                )
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            blob = " ".join(
                [resp.synthesized_answer]
                + [f"{gf.source_name} {gf.predicate} {gf.target_name}" for gf in resp.graph_facts]
                + [c.text for c in resp.chunk_contexts]
            ).lower()
        else:
            resp = await svc.query_graph_rag(
                GraphRAGQueryRequest(
                    tenant_id="t_enterprise_10k",
                    query=q_text,
                    caller_acl_groups=["public"],
                    top_k_chunks=6,
                    max_graph_hops=3,
                    use_adaptive_routing=True,
                    use_ppr_ranking=True,
                    enable_bipartite_passage_ppr=True,
                    enable_mmr_diversity=True,
                )
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if resp.route_taken.value == "HYBRID_DRIFT":
                drift_routed += 1
            if any("hipporag2_bipartite_passage_ppr" in c.retrieval_channels for c in resp.chunk_contexts):
                ppr_passage_hits += 1
            blob = " ".join(
                [resp.synthesized_answer]
                + [f"{gf.source_name} {gf.predicate} {gf.target_name}" for gf in resp.graph_facts]
                + [c.text for c in resp.chunk_contexts]
                + [json.dumps(cs) for cs in resp.community_summaries_used]
            ).lower()

        latencies_ms.append(dt_ms)
        hit_cnt = sum(1 for exp in expected if exp.lower() in blob)
        rec = hit_cnt / len(expected)
        all_recalls.append(rec)
        by_cat.setdefault(cat, []).append(rec)
        if not any(f.lower() in blob for f in forbidden):
            leak_free += 1

    return {
        "overall_recall": round(statistics.mean(all_recalls), 4),
        "recall_by_category": {k: round(statistics.mean(v), 4) for k, v in by_cat.items()},
        "abac_zero_leakage_rate": round(leak_free / len(queries), 4),
        "latency_p50_ms": _pct(latencies_ms, 50),
        "latency_p95_ms": _pct(latencies_ms, 95),
        "latency_p99_ms": _pct(latencies_ms, 99),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 2),
        "hybrid_drift_queries_routed": drift_routed,
        "queries_with_bipartite_ppr_passage_hits": ppr_passage_hits,
    }


async def main() -> None:
    skip_seed = "--skip-seed" in sys.argv
    t_total = time.perf_counter()
    print("=" * 100)
    print(" 10,000+ CHUNK LIVE ENTERPRISE VOLUME & 3-WAY SOTA RETRIEVAL ABLATION BENCHMARK")
    print("=" * 100)

    admin_dsn = _pg_dsn(PG_ADMIN_USER, PG_ADMIN_PASS)
    app_dsn = admin_dsn if skip_seed else _pg_dsn(APP_ROLE, APP_ROLE_PASS)

    embedder = SentenceTransformerEmbeddingProvider(
        default_dim=256,
        model_name="all-MiniLM-L6-v2",
        fallback_on_error=False,
        batch_size=128,
    )
    _ = embedder.embed_text("warmup", dim=384)

    model_router = FederatedEmbeddingModelRouter(embedder)
    model_router.register_model_provider("all-MiniLM-L6-v2", embedder, 384)
    model_router.register_model_provider("mpnet-base-768", embedder, 768)
    model_router.register_model_provider("bge-large-1024", embedder, 1024)
    model_router.register_model_provider("text-embedding-3-large", embedder, 1536)

    if skip_seed:
        _, eval_queries = build_10k_corpus_and_ablation_queries()
        pg_store = PostgresPgVectorStoreAdapter(
            dsn=app_dsn,
            embedding_provider=embedder,
            canonical_dim=256,
            allowed_legacy_tables=["public.legacy_*"],
            model_router=model_router,
            dsn_aliases={"analytics_replica": app_dsn},
        )
        neo_store = Neo4jOpenCypherGraphAdapter(uri=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASS)
        svc = EnterpriseKGOntologyService(
            vector_store=pg_store,
            graph_store=neo_store,
            embedding_provider=embedder,
            model_router=model_router,
        )
        try:
            print("[6] Running 60-Query 3-Way Retrieval Ablation against populated 10,104-chunk DB...", flush=True)
            res_vec = await evaluate_mode(svc, eval_queries, "vector_bm25_rrf_only")
            res_v1 = await evaluate_mode(svc, eval_queries, "graphrag_entity_only_v1")
            res_sota = await evaluate_mode(svc, eval_queries, "graphrag_sota_hipporag2_drift_mmr")
            t_burst = time.perf_counter()
            await asyncio.gather(
                *[
                    svc.query_graph_rag(
                        GraphRAGQueryRequest(
                            tenant_id="t_enterprise_10k",
                            query=eval_queries[i]["query"],
                            caller_acl_groups=["public"],
                            use_adaptive_routing=True,
                        )
                    )
                    for i in range(20)
                ]
            )
            concurrent_qps = round(20.0 / max(0.001, time.perf_counter() - t_burst), 2)
            assert res_sota["overall_recall"] > res_v1["overall_recall"]
            assert res_sota["overall_recall"] > res_vec["overall_recall"]
            assert res_sota["abac_zero_leakage_rate"] == 1.0
            print(
                json.dumps(
                    {
                        "concurrent_20_query_qps": concurrent_qps,
                        "process_rss_mb": _process_rss_mb(),
                        "ablation_60_queries": {
                            "1_vector_bm25_rrf_only": res_vec,
                            "2_graphrag_entity_only_hipporag1": res_v1,
                            "3_sota_hipporag2_bipartite_mmr_drift": res_sota,
                        },
                        "lift_sota_vs_vector_only": round(res_sota["overall_recall"] - res_vec["overall_recall"], 4),
                        "lift_sota_vs_entity_only_graphrag": round(res_sota["overall_recall"] - res_v1["overall_recall"], 4),
                    },
                    indent=2,
                ),
                flush=True,
            )
        finally:
            await svc.close()
        return

    await reset_stores(admin_dsn)
    os.environ["PGVECTOR_DSN"] = admin_dsn
    os.environ["KG_FABRIC_APP_ROLE_PASSWORD"] = APP_ROLE_PASS
    assert await asyncio.to_thread(cli_main, ["migrate-db", "--app-role", APP_ROLE]) == 0

    # 1. Seed 8 Physical Heterogeneous Legacy `pgvector` Tables (`384d`..`1536d`) from Live Wikipedia
    t_wiki = time.perf_counter()
    legacy_regs: list[VectorKBRegistration] = []
    wiki_articles_total = 0
    wiki_chunks_total = 0
    su_conn = await asyncpg.connect(admin_dsn)
    try:
        parser_svc = EnterpriseKGOntologyService(embedding_provider=embedder)
        for kb_id, dom, dim, model_id, titles in LEGACY_WIKI_TABLES:
            tbl = kb_id.replace("kb_leg_", "legacy_")
            await su_conn.execute(
                f"""
                CREATE TABLE {tbl} (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                );
                GRANT SELECT ON {tbl} TO {APP_ROLE};
                """
            )
            arts = await fetch_live_wikipedia_articles(titles)
            wiki_articles_total += len(arts)
            raw_wiki_docs = [
                RawDocumentInput(
                    doc_id="wiki_" + a["title"].lower().replace(" ", "_").replace("/", "_"),
                    kb_id=kb_id,
                    tenant_id="t_enterprise_10k",
                    domain_tag=dom,
                    title=a["title"],
                    source_uri=a["url"],
                    content=a["content"],
                )
                for a in arts
            ]
            parsed = parser_svc.node_parser.parse_documents_batch(raw_wiki_docs, native_kb_dim=dim)
            rows_to_seed = [
                (
                    f"{chk.doc_id}_{idx}",
                    chk.doc_id,
                    chk.text,
                    _vec_lit(chk.native_embedding),
                    json.dumps(chk.metadata),
                )
                for idx, chk in enumerate(parsed)
            ]
            if rows_to_seed:
                await su_conn.executemany(
                    f"INSERT INTO {tbl} VALUES ($1, $2, $3, $4::vector, $5::jsonb) ON CONFLICT DO NOTHING",
                    rows_to_seed,
                )
                wiki_chunks_total += len(rows_to_seed)
            legacy_regs.append(
                VectorKBRegistration(
                    kb_id=kb_id,
                    tenant_id="t_enterprise_10k",
                    domain_tag=dom,
                    source_type=KBSourceType.EXISTING_PGVECTOR_KB,
                    postgres_dsn_alias="analytics_replica",
                    table_name=tbl,
                    embedding_dim=dim,
                    embedding_model_id=model_id,
                )
            )
    finally:
        await su_conn.close()

    print(
        f"[1] Seeded {wiki_chunks_total} Wikipedia chunks ({wiki_articles_total} live articles) across "
        f"8 Heterogeneous Legacy pgvector Tables (384d/768d/1024d/1536d) in {round(time.perf_counter() - t_wiki, 2)}s"
    )

    # 2. Boot Production Runtime Service (`kg_app_user` NOBYPASSRLS + Neo4j 5 + Batched `all-MiniLM-L6-v2`)
    pg_store = PostgresPgVectorStoreAdapter(
        dsn=app_dsn,
        embedding_provider=embedder,
        canonical_dim=256,
        allowed_legacy_tables=["public.legacy_*"],
        model_router=model_router,
        dsn_aliases={"analytics_replica": app_dsn},
    )
    neo_store = Neo4jOpenCypherGraphAdapter(uri=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASS)
    pii_hmac = PresidioPIIRedactor(
        mode=PIIRedactionMode.HMAC_PSEUDONYMIZE,
        hmac_secret_key="enterprise-10k-benchmark-hmac-key",
    )
    svc = EnterpriseKGOntologyService(
        vector_store=pg_store,
        graph_store=neo_store,
        embedding_provider=embedder,
        model_router=model_router,
        pii_redactor=pii_hmac,
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
    )

    try:
        docs, eval_queries = build_10k_corpus_and_ablation_queries()
        t_ing = time.perf_counter()
        ingested = await svc.ingest_raw_documents(docs, native_kb_dim=384)
        await svc.register_vector_kbs_batch(legacy_regs)
        ing_sec = round(time.perf_counter() - t_ing, 2)
        wh_summary = await ingest_multi_platform_warehouse_estate(svc, admin_dsn)
        total_seeded_chunks = len(ingested) + wiki_chunks_total
        ing_rate = round(len(ingested) / max(0.01, ing_sec), 1)
        print(
            f"[2] Ingested {len(docs):,} multi-section enterprise documents -> {len(ingested):,} chunks "
            f"(+{wiki_chunks_total} legacy Wikipedia = {total_seeded_chunks:,} unstructured chunks) in {ing_sec}s "
            f"({ing_rate} chunks/sec batched `all-MiniLM-L6-v2` + Postgres HNSW/GIN)\n"
            f"    + Structured Multi-Platform Warehouse Estate in {wh_summary['warehouse_ingest_sec']}s: "
            f"{wh_summary['databricks_tables']} Databricks UC tables ({wh_summary['databricks_columns_indexed']} key/tagged cols indexed, "
            f"{wh_summary['databricks_columns_pruned_from_graph']} cols pruned), {wh_summary['snowflake_tables']} Snowflake tables, "
            f"{wh_summary['dbt_models_and_sources']} dbt nodes, {wh_summary['implicit_joins_mined']} SQL-mined joins, "
            f"live Postgres+SQLite auto-hydration & drift retraction verified!"
        )
        assert total_seeded_chunks >= 10000, f"Expected >=10,000 chunks, got {total_seeded_chunks}"

        # 3. Induce Ontology + Cold Build 10,000+ Chunk Knowledge Graph
        t_ind = time.perf_counter()
        tbox_before = await svc.load_or_get_tbox("t_enterprise_10k")
        preserved_wh_classes = dict(tbox_before.classes)
        preserved_wh_rels = dict(tbox_before.relations)
        tbox_ind, ind_rep = await svc.induce_and_align_ontology(tenant_id="t_enterprise_10k", tbox_version="3.2.0")
        for cname, cdef in preserved_wh_classes.items():
            tbox_ind.classes.setdefault(cname, cdef)
        for rname, rdef in preserved_wh_rels.items():
            tbox_ind.relations.setdefault(rname, rdef)
        svc._tboxes["t_enterprise_10k"] = tbox_ind
        await svc.vector_store.save_tbox(tbox_ind)
        await svc.graph_store.persist_ontology_tbox(tbox_ind)
        await svc.induce_and_align_ontology(tenant_id="t_bio_10k", tbox_version="3.2.0")
        ind_sec = round(time.perf_counter() - t_ind, 2)
        print(
            f"[3] Sub-Linear Ontology Induction across {ind_rep.kbs_scanned} KBs ({ind_rep.total_chunks_inspected if hasattr(ind_rep, 'total_chunks_inspected') else ind_rep.total_chunks_across_kbs:,} chunks "
            f"compressed to {ind_rep.sampled_centroid_chunks} medoid/outlier chunks) in {ind_sec}s"
        )

        t_bld = time.perf_counter()
        rep_10k = await svc.build_or_update_knowledge_graph(tenant_id="t_enterprise_10k", incremental=True)
        rep_bio = await svc.build_or_update_knowledge_graph(tenant_id="t_bio_10k", incremental=True)
        bld_sec = round(time.perf_counter() - t_bld, 2)
        bld_rate = round((rep_10k.total_chunks_inspected + rep_bio.total_chunks_inspected) / max(0.01, bld_sec), 1)
        print(
            f"[4] Cold Built {rep_10k.total_chunks_inspected + rep_bio.total_chunks_inspected:,} Chunks in {bld_sec}s ({bld_rate} chunks/sec):\n"
            f"    - t_enterprise_10k: {rep_10k.total_chunks_inspected:,} chunks -> {rep_10k.canonical_entities_after_er:,} entities, "
            f"{rep_10k.active_edges_upserted:,} active edges (Cross-KB merges: {rep_10k.cross_kb_merged_entities:,}, "
            f"Sibling collisions prevented: {rep_10k.sibling_collisions_prevented:,})\n"
            f"    - t_bio_10k:        {rep_bio.total_chunks_inspected:,} chunks -> {rep_bio.canonical_entities_after_er:,} entities, "
            f"{rep_bio.active_edges_upserted:,} active edges"
        )

        # 4. Incremental CDC Sync Latency on 10,000+ Chunks (0-delta & 5-doc delta)
        t_cdc0 = time.perf_counter()
        rep_cdc0 = await svc.build_or_update_knowledge_graph(tenant_id="t_enterprise_10k", incremental=True)
        cdc0_sec = round(time.perf_counter() - t_cdc0, 2)
        assert rep_cdc0.delta_chunks_extracted == 0

        delta_docs = [
            RawDocumentInput(
                doc_id=f"delta_hotfix_{k}",
                kb_id="kb_sre_payments",
                tenant_id="t_enterprise_10k",
                domain_tag="sre_cloud",
                title=f"Hotfix Advisory {k}",
                acl_groups=["public"],
                content=f"Microservice payments-svc-0{k} depends on aurora-payments-db-0{k}.",
            )
            for k in range(1, 6)
        ]
        await svc.ingest_raw_documents(delta_docs, native_kb_dim=384)
        t_cdc5 = time.perf_counter()
        rep_cdc5 = await svc.build_or_update_knowledge_graph(tenant_id="t_enterprise_10k", incremental=True)
        cdc5_sec = round(time.perf_counter() - t_cdc5, 2)
        assert rep_cdc5.delta_chunks_extracted == 5
        print(
            f"[5] Incremental CDC Sync (HNSW-backed ER) on {rep_cdc5.total_chunks_inspected:,}-chunk tenant: "
            f"0-delta pass={cdc0_sec}s | 5-chunk delta pass={cdc5_sec}s"
        )

        # Live Zero-Re-Extraction ACL Grant -> Verify -> Revoke on 10,500+ chunk Postgres + Neo4j DB!
        t_acl = time.perf_counter()
        acl_grant_rep = await svc.sync_acl_grants(
            tenant_id="t_enterprise_10k",
            grants=[
                {
                    "kb_id": "kb_wh_snowflake",
                    "table_fqn": "SNOW_PROD.PAYMENTS.EXEC_BONUS_POOL_05",
                    "acl_groups": ["public", "sre_internal"],
                }
            ],
        )
        assert acl_grant_rep["chunks_updated"] >= 1
        q_granted = await svc.search_vector_chunks(
            ChunkSearchRequest(
                tenant_id="t_enterprise_10k",
                query="SNOW_PROD.PAYMENTS.EXEC_BONUS_POOL_05 SNOW_SECRET_BONUS_999",
                top_k=3,
                caller_acl_groups=["public"],
            )
        )
        assert any("SNOW_SECRET_BONUS_999" in c.text for c in q_granted)
        await svc.sync_acl_grants(
            tenant_id="t_enterprise_10k",
            grants=[
                {
                    "kb_id": "kb_wh_snowflake",
                    "table_fqn": "SNOW_PROD.PAYMENTS.EXEC_BONUS_POOL_05",
                    "acl_groups": ["sre_internal"],
                }
            ],
        )
        acl_sync_ms = round((time.perf_counter() - t_acl) * 1000.0, 2)
        print(
            f"[5b] Live Zero-Re-Extraction ACL Grant + Verify + Revoke on Postgres RLS & Neo4j completed in {acl_sync_ms}ms!"
        )

        # 5. Head-to-Head 3-Way Retrieval Ablation (75 Stratified Queries across 5 Categories & 10,500+ Chunks!)
        print(f"[6] Running {len(eval_queries)}-Query 3-Way Retrieval Ablation across 5 Query Categories...")
        res_vec = await evaluate_mode(svc, eval_queries, "vector_bm25_rrf_only")
        res_v1 = await evaluate_mode(svc, eval_queries, "graphrag_entity_only_v1")
        res_sota = await evaluate_mode(svc, eval_queries, "graphrag_sota_hipporag2_drift_mmr")

        # 20x Concurrent Query Burst Latency Test
        t_burst = time.perf_counter()
        burst_qs = [eval_queries[i]["query"] for i in range(20)]
        await asyncio.gather(
            *[
                svc.query_graph_rag(
                    GraphRAGQueryRequest(
                        tenant_id="t_enterprise_10k",
                        query=bq,
                        caller_acl_groups=["public"],
                        use_adaptive_routing=True,
                    )
                )
                for bq in burst_qs
            ]
        )
        concurrent_qps = round(20.0 / max(0.001, time.perf_counter() - t_burst), 2)

        assert res_sota["overall_recall"] > res_v1["overall_recall"], (
            f"Expected SOTA HippoRAG-2+MMR+DRIFT ({res_sota['overall_recall']}) > Entity-Only v1 ({res_v1['overall_recall']})"
        )
        assert res_sota["overall_recall"] > res_vec["overall_recall"], (
            f"Expected SOTA GraphRAG ({res_sota['overall_recall']}) > Vector-Only ({res_vec['overall_recall']})"
        )
        assert res_sota["abac_zero_leakage_rate"] == 1.0

        report = {
            "total_chunks_indexed": rep_cdc5.total_chunks_inspected + rep_bio.total_chunks_inspected,
            "t_enterprise_10k_chunks": rep_cdc5.total_chunks_inspected,
            "t_enterprise_10k_entities": rep_10k.canonical_entities_after_er,
            "t_enterprise_10k_active_edges": rep_10k.active_edges_upserted,
            "cross_kb_merged_entities": rep_10k.cross_kb_merged_entities,
            "sibling_collisions_prevented": rep_10k.sibling_collisions_prevented,
            "wikipedia_legacy_tables_fanout": len(LEGACY_WIKI_TABLES),
            "wikipedia_live_articles": wiki_articles_total,
            "ingest_wall_sec": ing_sec,
            "ingest_throughput_chunks_per_sec": ing_rate,
            "ontology_induction_sec": ind_sec,
            "cold_kg_build_wall_sec": bld_sec,
            "cold_kg_build_chunks_per_sec": bld_rate,
            "incremental_0_delta_sec": cdc0_sec,
            "incremental_5_delta_sec": cdc5_sec,
            "live_acl_grant_verify_revoke_ms": acl_sync_ms,
            "warehouse_auto_ontology_summary": wh_summary,
            "concurrent_20_query_qps": concurrent_qps,
            "process_rss_mb": _process_rss_mb(),
            "ablation_75_queries": {
                "1_vector_bm25_rrf_only": res_vec,
                "2_graphrag_entity_only_hipporag1": res_v1,
                "3_sota_hipporag2_bipartite_mmr_drift": res_sota,
            },
            "lift_sota_vs_vector_only": round(res_sota["overall_recall"] - res_vec["overall_recall"], 4),
            "lift_sota_vs_entity_only_graphrag": round(res_sota["overall_recall"] - res_v1["overall_recall"], 4),
            "total_benchmark_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        print("=" * 100)
        print(" 10,000+ CHUNK VOLUME & RETRIEVAL ABLATION RESULTS:")
        print(json.dumps(report, indent=2))
        print("=" * 100)
    finally:
        await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
