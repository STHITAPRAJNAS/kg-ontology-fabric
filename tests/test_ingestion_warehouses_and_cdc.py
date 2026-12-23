from __future__ import annotations

import time
from typing import Any

import pytest

from llm_fakes import direction_answers

from enterprise_kg_fabric import (
    AuthConfig,
    AuthMode,
    EnterpriseKGOntologyService,
    RawDocumentInput,
    UpperOntologyCategory,
    create_hs256_jwt,
    create_kg_fabric_app,
)
from tests._asgi_helpers import _asgi_request

def test_databricks_snowflake_dbt_auto_ontology_and_cross_plane_bridge() -> None:
    """
    End-to-end verification of the unified Structured Data Platform Auto-Ontology Connector:
      1. Databricks Unity Catalog payload (`from_databricks_unity_catalog_payload`) via `POST /v1/catalog/ingest`.
      2. Snowflake `INFORMATION_SCHEMA` payload (`from_snowflake_information_schema`) via MCP `ingest_data_platform_catalog`.
      3. dbt `manifest.json` lineage DAG (`from_dbt_manifest`) via `POST /v1/catalog/dbt-manifest`.
      4. RBAC & tenant isolation: `reader` gets 403 and cross-tenant `writer` gets 403 on `/v1/catalog/ingest`.
      5. Cross-Plane Bridge: connects unstructured SRE KB (`payments-svc-01`) <-> Databricks table
         (`prod.payments.ledger_txns`) <-> dbt/Snowflake Gold metric table (`gold.finance.daily_revenue`)
         <-> unstructured Compliance KB (`PCI-DSS-4.0`), preserving N-ary FK join qualifiers (`from_column`, `to_column`).
      6. ABAC security trimming on a restricted Snowflake table (`finance_secret`) prevents leakage to `public` callers.
      7. W3C OWL 2 / SHACL Turtle export (`GET /v1/ontology/export.ttl`) includes `DataTable`, `DataColumn`,
         `MetricDefinition`, `JOINS_WITH`, and `DERIVED_FROM`.
    """
    import asyncio
    from enterprise_kg_fabric import (
        CatalogIngestionRequest,
        DataPlatformCatalogIngestor,
        GraphRAGQueryRequest,
        resolve_domain_pack,
    )

    assert any(r[1] == "DataTable" for r in resolve_domain_pack("data_catalog").class_discovery_rules)
    assert any(r[1] == "DataTable" for r in resolve_domain_pack("unified").class_discovery_rules)
    assert any(r[1] == "Microservice" for r in resolve_domain_pack("unified").class_discovery_rules)

    async def _run() -> None:
        svc = EnterpriseKGOntologyService(
            min_kb_support_for_approval=1,
            min_chunk_support_for_approval=1,
            domain_pack="unified",
        )
        jwt_secret = "catalog-auto-ontology-jwt-secret-key-at-least-32-bytes"
        app = create_kg_fabric_app(
            service=svc,
            auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=jwt_secret),
        )
        exp = int(time.time()) + 3600
        writer_jwt = create_hs256_jwt(
            {
                "sub": "data_eng",
                "tenant_id": "t_unified",
                "acl_groups": ["public", "finance_secret"],
                "roles": ["reader", "writer"],
                "exp": exp,
            },
            jwt_secret,
        )
        public_reader_jwt = create_hs256_jwt(
            {
                "sub": "analyst_pub",
                "tenant_id": "t_unified",
                "acl_groups": ["public"],
                "roles": ["reader"],
                "exp": exp,
            },
            jwt_secret,
        )
        other_tenant_writer_jwt = create_hs256_jwt(
            {
                "sub": "other_eng",
                "tenant_id": "t_other",
                "acl_groups": ["public"],
                "roles": ["reader", "writer"],
                "exp": exp,
            },
            jwt_secret,
        )
        hdr_w = {"Authorization": f"Bearer {writer_jwt}"}
        hdr_r = {"Authorization": f"Bearer {public_reader_jwt}"}
        hdr_other = {"Authorization": f"Bearer {other_tenant_writer_jwt}"}

        # 1. Ingest unstructured SRE + Compliance docs into separate pgvector KBs
        code, _ = await _asgi_request(
            app,
            "POST",
            "/v1/documents/ingest",
            headers=hdr_w,
            json_body={
                "documents": [
                    RawDocumentInput(
                        doc_id="doc_sre_pay",
                        kb_id="kb_sre_unstructured",
                        tenant_id="t_unified",
                        domain_tag="sre",
                        title="Payments SRE Runbook",
                        acl_groups=["public"],
                        content=(
                            "Microservice payments-svc-01 depends on aurora-pay-01 and streams settlement "
                            "records into Databricks prod.payments.ledger_txns."
                        ),
                    ).model_dump(),
                    RawDocumentInput(
                        doc_id="doc_comp_pci",
                        kb_id="kb_compliance_unstructured",
                        tenant_id="t_unified",
                        domain_tag="compliance",
                        title="PCI Compliance Policy",
                        acl_groups=["public"],
                        content=(
                            "Compliance standard PCI-DSS-4.0 requires strict tokenization on cardholder "
                            "ledgers and mandates quarterly audit controls."
                        ),
                    ).model_dump(),
                ]
            },
        )
        assert code == 200

        # 2. Build Databricks Unity Catalog payload and test RBAC + cross-tenant guards
        dbx_tables = DataPlatformCatalogIngestor.from_databricks_unity_catalog_payload(
            tables_payload=[
                {
                    "catalog_name": "prod",
                    "schema_name": "payments",
                    "name": "ledger_txns",
                    "table_type": "MANAGED",
                    "comment": "Core settlement ledger written by payments-svc-01",
                    "owner": "payments-data-team",
                    "columns": [
                        {"name": "txn_id", "type_text": "BIGINT", "nullable": False, "comment": "Primary txn key"},
                        {"name": "customer_id", "type_text": "STRING", "nullable": False, "comment": "FK to customers"},
                        {"name": "amount_usd", "type_text": "DECIMAL(18,2)", "nullable": False},
                    ],
                    "table_constraints": [
                        {
                            "primary_key_constraint": {"child_columns": ["txn_id"]},
                        },
                        {
                            "foreign_key_constraint": {
                                "name": "fk_ledger_customer",
                                "child_columns": ["customer_id"],
                                "parent_table": "prod.payments.customers",
                                "parent_columns": ["customer_id"],
                            }
                        },
                    ],
                    "properties": {
                        "source_services": "payments-svc-01",
                        "compliance_tags": "PCI-DSS-4.0",
                        "metrics": "GrossPaymentVolume",
                        "business_terms": "SettledPayment",
                    },
                }
            ],
            lineage_payload=[
                {
                    "source_table_full_name": "raw.payments.events_cdc",
                    "target_table_full_name": "prod.payments.ledger_txns",
                }
            ],
        )
        dbx_req = CatalogIngestionRequest(
            tenant_id="t_unified",
            kb_id="kb_databricks_uc",
            platform="databricks",
            tables=dbx_tables,
            auto_build_graph=True,
        )

        # Reader blocked (403)
        code_r, _ = await _asgi_request(
            app, "POST", "/v1/catalog/ingest", headers=hdr_r, json_body=dbx_req.model_dump()
        )
        assert code_r == 403

        # Cross-tenant writer blocked (403)
        code_other, _ = await _asgi_request(
            app, "POST", "/v1/catalog/ingest", headers=hdr_other, json_body=dbx_req.model_dump()
        )
        assert code_other == 403

        # Authorized writer succeeds (200)
        code_dbx, dbx_rep = await _asgi_request(
            app, "POST", "/v1/catalog/ingest", headers=hdr_w, json_body=dbx_req.model_dump()
        )
        assert code_dbx == 200
        assert dbx_rep["tables_ingested"] == 1
        assert dbx_rep["columns_indexed"] == 3
        assert dbx_rep["foreign_keys_linked"] == 1
        assert dbx_rep["lineage_edges_linked"] == 1
        assert dbx_rep["cross_plane_bridges_linked"] == 2
        assert dbx_rep["tbox_classes_added"] >= 6
        assert dbx_rep["tbox_relations_added"] >= 6

        # 3. Ingest Snowflake INFORMATION_SCHEMA payload via MCP `ingest_data_platform_catalog`
        #    (includes an ABAC-restricted `finance_secret` table!)
        sf_tables = DataPlatformCatalogIngestor.from_snowflake_information_schema(
            tables_rows=[
                {
                    "TABLE_CATALOG": "SNOW_PROD",
                    "TABLE_SCHEMA": "FINANCE",
                    "TABLE_NAME": "EXEC_COMP_LEDGER",
                    "TABLE_TYPE": "BASE TABLE",
                    "COMMENT": "Confidential board executive compensation table with bonus_pool_secret_991.",
                    "TABLE_OWNER": "finops-admin",
                }
            ],
            columns_rows=[
                {
                    "TABLE_CATALOG": "SNOW_PROD",
                    "TABLE_SCHEMA": "FINANCE",
                    "TABLE_NAME": "EXEC_COMP_LEDGER",
                    "COLUMN_NAME": "EXEC_ID",
                    "DATA_TYPE": "VARCHAR",
                    "IS_NULLABLE": "NO",
                }
            ],
            default_acl_groups=["finance_secret"],
        )
        sf_req = CatalogIngestionRequest(
            tenant_id="t_unified",
            kb_id="kb_snowflake_wh",
            platform="snowflake",
            tables=sf_tables,
            default_acl_groups=["finance_secret"],
            auto_build_graph=True,
        )
        code_mcp, mcp_rep = await _asgi_request(
            app,
            "POST",
            "/v1/mcp/call",
            headers=hdr_w,
            json_body={
                "tool_name": "ingest_data_platform_catalog",
                "arguments": sf_req.model_dump(),
            },
        )
        assert code_mcp == 200
        assert mcp_rep["result"]["tables_ingested"] == 1
        assert mcp_rep["result"]["platform"] == "snowflake"

        # 4. Ingest dbt manifest.json via `POST /v1/catalog/dbt-manifest`
        dbt_manifest = {
            "nodes": {
                "model.finance.daily_revenue": {
                    "resource_type": "model",
                    "database": "gold",
                    "schema": "finance",
                    "alias": "daily_revenue",
                    "description": "Certified daily revenue rollup derived from prod.payments.ledger_txns.",
                    "depends_on": {"nodes": ["source.payments.ledger_txns"]},
                    "columns": {
                        "rev_date": {"data_type": "DATE", "description": "Settlement date"},
                        "net_revenue_usd": {"data_type": "DECIMAL(18,2)", "description": "Net USD revenue"},
                    },
                    "meta": {
                        "owner": "analytics-eng",
                        "metrics": ["DailyNetRevenue"],
                        "compliance_tags": ["PCI-DSS-4.0"],
                    },
                }
            },
            "sources": {
                "source.payments.ledger_txns": {
                    "database": "prod",
                    "schema": "payments",
                    "identifier": "ledger_txns",
                }
            },
        }
        code_dbt, dbt_rep = await _asgi_request(
            app,
            "POST",
            "/v1/catalog/dbt-manifest",
            headers=hdr_w,
            json_body={
                "tenant_id": "t_unified",
                "kb_id": "kb_dbt_models",
                "manifest": dbt_manifest,
                "default_acl_groups": ["public"],
                "auto_build_graph": True,
            },
        )
        assert code_dbt == 200
        assert dbt_rep["tables_ingested"] == 2
        assert dbt_rep["lineage_edges_linked"] >= 1

        # 5. Verify N-ary FK join qualifiers & cross-plane edges exist in the Knowledge Graph
        all_edges = await svc.graph_store.get_all_edges("t_unified", active_only=True)
        fk_edges = [e for e in all_edges if e.predicate == "JOINS_WITH"]
        assert len(fk_edges) >= 1
        assert fk_edges[0].qualifiers.get("from_column") == "customer_id"
        assert fk_edges[0].qualifiers.get("to_column") == "customer_id"
        assert any(e.predicate == "SOURCED_FROM_SERVICE" for e in all_edges)
        assert any(e.predicate == "DERIVED_FROM" for e in all_edges)

        # 6. Cross-Plane GraphRAG Query bridges SRE + Databricks + dbt + Compliance!
        rag = await svc.query_graph_rag(
            GraphRAGQueryRequest(
                tenant_id="t_unified",
                query="Which tables, metrics, and compliance standards connect to payments-svc-01 and ledger_txns?",
                caller_acl_groups=["public"],
                max_graph_hops=3,
                use_adaptive_routing=True,
            )
        )
        facts_blob = " ".join(
            f"{f.source_name} {f.predicate} {f.target_name}" for f in rag.graph_facts
        )
        assert "prod.payments.ledger_txns" in facts_blob
        assert "PCI-DSS-4.0" in facts_blob or "payments-svc-01" in facts_blob

        # 7. ABAC zero-leakage: public reader MUST NOT see `EXEC_COMP_LEDGER` / `bonus_pool_secret_991`
        code_pub_q, pub_q = await _asgi_request(
            app,
            "POST",
            "/v1/rag/query",
            headers=hdr_r,
            json_body={
                "tenant_id": "t_unified",
                "query": "What is in SNOW_PROD.FINANCE.EXEC_COMP_LEDGER bonus_pool_secret_991?",
            },
        )
        assert code_pub_q == 200
        pub_evidence = (
            str(pub_q.get("synthesized_answer", ""))
            + str(pub_q.get("chunk_contexts", []))
            + str(pub_q.get("graph_facts", []))
        )
        assert "bonus_pool_secret_991" not in pub_evidence
        assert "EXEC_COMP_LEDGER" not in pub_evidence

        # 8. W3C OWL 2 / SHACL Turtle export includes Data Catalog TBox classes & predicates
        code_ttl, ttl_text = await _asgi_request(
            app,
            "GET",
            "/v1/ontology/export.ttl",
            params={"tenant_id": "t_unified"},
            headers=hdr_r,
        )
        assert code_ttl == 200
        for sym in ("DataTable", "DataColumn", "MetricDefinition", "JOINS_WITH", "DERIVED_FROM"):
            assert sym in ttl_text

        await svc.close()

    asyncio.run(_run())


def test_enterprise_hyperscale_five_upgrades() -> None:
    """
    Verifies all 5 enterprise-scale production upgrades:
      1. HNSW-backed incremental ER + decoupled Leiden community refresh (`get_all_entities` /
         `get_all_edges` called ZERO times during incremental build with `refresh_communities=False`).
      2. Column-pruning mode (`column_graph_mode='key_and_tagged'`) + SQL query-log implicit-join
         & CTAS/INSERT/MERGE lineage miner (`POST /v1/catalog/mine-sql-history`).
      3. Enterprise warehouse auth: real RS256 Snowflake Key-Pair JWT generation & verification +
         Databricks OAuth M2M / HTTPS guardrails.
      4. Live zero-re-extraction ACL/Grant sync (`POST /v1/acls/sync`, admin-only): grants & revokes
         access across chunks, entities, and edges without re-embedding or re-extracting.
      5. Amazon Neptune strict OpenCypher 9 dialect compliance: zero Neo4j-5-only syntax
         (`COUNT {`, `CALL {`, `elementId(`, `apoc.`) across all Neptune query paths.
    """
    import asyncio
    import jwt as pyjwt
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from enterprise_kg_fabric import (
        CatalogColumnSpec,
        CatalogForeignKeySpec,
        CatalogIngestionRequest,
        CatalogTableSpec,
        DataPlatformCatalogIngestor,
        NeptuneOpenCypherGraphAdapter,
        SqlQueryHistoryRecord,
        SqlQueryMiningRequest,
    )

    async def _run() -> None:
        svc = EnterpriseKGOntologyService(
            min_kb_support_for_approval=1,
            min_chunk_support_for_approval=1,
            domain_pack="unified",
        )
        jwt_secret = "enterprise-five-upgrades-jwt-secret-key-at-least-32-bytes"
        app = create_kg_fabric_app(
            service=svc,
            auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=jwt_secret),
        )
        exp = int(time.time()) + 3600
        admin_jwt = create_hs256_jwt(
            {
                "sub": "ent_admin",
                "tenant_id": "t_ent",
                "acl_groups": ["public", "finance_secret"],
                "roles": ["admin"],
                "exp": exp,
            },
            jwt_secret,
        )
        writer_jwt = create_hs256_jwt(
            {
                "sub": "ent_writer",
                "tenant_id": "t_ent",
                "acl_groups": ["public", "finance_secret"],
                "roles": ["reader", "writer"],
                "exp": exp,
            },
            jwt_secret,
        )
        pub_reader_jwt = create_hs256_jwt(
            {
                "sub": "ent_reader",
                "tenant_id": "t_ent",
                "acl_groups": ["public"],
                "roles": ["reader"],
                "exp": exp,
            },
            jwt_secret,
        )
        hdr_adm = {"Authorization": f"Bearer {admin_jwt}"}
        hdr_w = {"Authorization": f"Bearer {writer_jwt}"}
        hdr_r = {"Authorization": f"Bearer {pub_reader_jwt}"}

        # --- Upgrade 1: HNSW-backed ER + Decoupled Leiden (ZERO full-graph scans on incremental build) ---
        await svc.ingest_raw_documents(
            [
                RawDocumentInput(
                    doc_id="d1",
                    kb_id="kb_sre",
                    tenant_id="t_ent",
                    domain_tag="sre",
                    title="Service A",
                    acl_groups=["public"],
                    content="Microservice billing-core-01 depends on aurora-billing-01.",
                )
            ]
        )
        await svc.induce_and_align_ontology(tenant_id="t_ent")
        await svc.build_or_update_knowledge_graph(tenant_id="t_ent", incremental=True)

        # Ingest a second KB mentioning the same service with surface variation, spy on full-graph scans
        await svc.ingest_raw_documents(
            [
                RawDocumentInput(
                    doc_id="d2",
                    kb_id="kb_sec",
                    tenant_id="t_ent",
                    domain_tag="secops",
                    title="Security B",
                    acl_groups=["public"],
                    content="Microservice billing-core-01 is governed by PCI-DSS-4.0.",
                )
            ]
        )
        full_ent_scans = 0
        full_edge_scans = 0
        orig_get_all_ents = svc.graph_store.get_all_entities
        orig_get_all_edges = svc.graph_store.get_all_edges

        async def _spy_ents(tid: str):
            nonlocal full_ent_scans
            full_ent_scans += 1
            return await orig_get_all_ents(tid)

        async def _spy_edges(tid: str, active_only: bool = True):
            nonlocal full_edge_scans
            full_edge_scans += 1
            return await orig_get_all_edges(tid, active_only=active_only)

        svc.graph_store.get_all_entities = _spy_ents  # type: ignore[method-assign]
        svc.graph_store.get_all_edges = _spy_edges  # type: ignore[method-assign]

        rep_inc = await svc.build_or_update_knowledge_graph(
            tenant_id="t_ent",
            incremental=True,
            use_hnsw_er=True,
            refresh_communities=False,
        )
        assert full_ent_scans == 0, f"Expected 0 full entity scans under HNSW ER, got {full_ent_scans}"
        assert full_edge_scans == 0, f"Expected 0 full edge scans when refresh_communities=False, got {full_edge_scans}"
        assert rep_inc.canonical_entities_after_er >= 3

        svc.graph_store.get_all_entities = orig_get_all_ents  # type: ignore[method-assign]
        svc.graph_store.get_all_edges = orig_get_all_edges  # type: ignore[method-assign]

        # Decoupled community refresh endpoint works cleanly
        code_comm, comm_rep = await _asgi_request(
            app,
            "POST",
            "/v1/graph/communities/refresh",
            headers=hdr_w,
            json_body={"tenant_id": "t_ent"},
        )
        assert code_comm == 200
        assert comm_rep["communities_materialized"] >= 1

        # --- Upgrade 2a: Column-pruning mode (`key_and_tagged`) ---
        cat_req = CatalogIngestionRequest(
            tenant_id="t_ent",
            kb_id="kb_wh_pruned",
            platform="databricks",
            column_graph_mode="key_and_tagged",
            tables=[
                CatalogTableSpec(
                    catalog_name="prod",
                    schema_name="fin",
                    table_name="invoices",
                    acl_groups=["finance_secret"],
                    comment="Confidential invoices table with secret_audit_code_42.",
                    columns=[
                        CatalogColumnSpec(name="invoice_id", data_type="BIGINT", is_primary_key=True),
                        CatalogColumnSpec(name="customer_id", data_type="STRING"),
                        CatalogColumnSpec(name="tax_id", data_type="STRING", tags={"pii": "restricted"}),
                        CatalogColumnSpec(name="notes_text", data_type="STRING"),
                        CatalogColumnSpec(name="created_ts", data_type="TIMESTAMP"),
                    ],
                    foreign_keys=[
                        CatalogForeignKeySpec(
                            from_column="customer_id",
                            to_table="prod.fin.customers",
                            to_column="customer_id",
                        )
                    ],
                )
            ],
            auto_build_graph=True,
        )
        code_cat, cat_rep = await _asgi_request(
            app, "POST", "/v1/catalog/ingest", headers=hdr_w, json_body=cat_req.model_dump()
        )
        assert code_cat == 200
        assert cat_rep["columns_indexed"] == 3  # PK + FK + tagged only
        assert cat_rep["columns_pruned_from_graph"] == 2  # notes_text + created_ts pruned from graph

        # --- Upgrade 2b: SQL Query-Log Implicit-Join & Lineage Miner ---
        mine_req = SqlQueryMiningRequest(
            tenant_id="t_ent",
            kb_id="kb_sql_history",
            platform="snowflake",
            min_observed_count=2,
            queries=[
                SqlQueryHistoryRecord(
                    query_text=(
                        "CREATE OR REPLACE TABLE gold.fin.rev_rollup AS "
                        "SELECT i.invoice_id, c.region FROM prod.fin.invoices i "
                        "INNER JOIN prod.fin.customers c ON i.customer_id = c.customer_id"
                    ),
                    execution_count=7,
                    acl_groups=["public"],
                )
            ],
            auto_build_graph=True,
        )
        code_mine, mine_rep = await _asgi_request(
            app, "POST", "/v1/catalog/mine-sql-history", headers=hdr_w, json_body=mine_req.model_dump()
        )
        assert code_mine == 200
        assert mine_rep["implicit_joins_discovered"] == 1
        assert mine_rep["lineage_edges_discovered"] >= 2

        all_edges = await svc.graph_store.get_all_edges("t_ent", active_only=True)
        mined_joins = [
            e for e in all_edges
            if e.predicate == "JOINS_WITH" and e.qualifiers.get("discovered_from") == "sql_query_history"
        ]
        assert len(mined_joins) >= 1
        assert mined_joins[0].qualifiers.get("observed_query_count") == 7

        # --- Upgrade 3: Snowflake Key-Pair RS256 JWT + Databricks OAuth/HTTPS Guardrails ---
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem_bytes = rsa_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        sf_jwt = DataPlatformCatalogIngestor.generate_snowflake_keypair_jwt(
            account="acme_prod.us-east-1",
            user="svc_kg_fabric",
            private_key_pem=pem_bytes,
        )
        decoded = pyjwt.decode(sf_jwt, rsa_key.public_key(), algorithms=["RS256"])
        assert decoded["sub"] == "ACME_PROD.SVC_KG_FABRIC"
        assert decoded["iss"].startswith("ACME_PROD.SVC_KG_FABRIC.SHA256:")

        with pytest.raises(ValueError, match="https://"):
            await DataPlatformCatalogIngestor.fetch_databricks_unity_catalog(
                host="http://insecure.databricks.com", catalog_name="prod", token="tok"
            )

        # --- Upgrade 4: Live Zero-Re-Extraction ACL / Grant Sync (`POST /v1/acls/sync`) ---
        # Public reader initially cannot see `prod.fin.invoices` / `secret_audit_code_42`
        code_q0, q0 = await _asgi_request(
            app,
            "POST",
            "/v1/rag/query",
            headers=hdr_r,
            json_body={"tenant_id": "t_ent", "query": "What is in prod.fin.invoices secret_audit_code_42?"},
        )
        assert code_q0 == 200
        assert "secret_audit_code_42" not in str(q0.get("chunk_contexts", []))

        # Writer is blocked from `/v1/acls/sync` (admin-only!)
        code_acl_w, _ = await _asgi_request(
            app,
            "POST",
            "/v1/acls/sync",
            headers=hdr_w,
            json_body={
                "tenant_id": "t_ent",
                "grants": [{"kb_id": "kb_wh_pruned", "table_fqn": "prod.fin.invoices", "acl_groups": ["public"]}],
            },
        )
        assert code_acl_w == 403

        # Admin grants `public` access live without re-extracting or rebuilding the graph
        code_acl_grant, acl_rep = await _asgi_request(
            app,
            "POST",
            "/v1/acls/sync",
            headers=hdr_adm,
            json_body={
                "tenant_id": "t_ent",
                "grants": [
                    {
                        "kb_id": "kb_wh_pruned",
                        "table_fqn": "prod.fin.invoices",
                        "acl_groups": ["public", "finance_secret"],
                    }
                ],
            },
        )
        assert code_acl_grant == 200
        assert acl_rep["chunks_updated"] >= 1
        assert acl_rep["entities_updated"] >= 1

        # Public reader IMMEDIATELY sees `secret_audit_code_42`
        code_q1, q1 = await _asgi_request(
            app,
            "POST",
            "/v1/rag/query",
            headers=hdr_r,
            json_body={"tenant_id": "t_ent", "query": "What is in prod.fin.invoices secret_audit_code_42?"},
        )
        assert code_q1 == 200
        assert "secret_audit_code_42" in str(q1.get("chunk_contexts", []))

        # Admin revokes `public` back to `finance_secret` -> immediately blocked again!
        code_acl_rev, _ = await _asgi_request(
            app,
            "POST",
            "/v1/acls/sync",
            headers=hdr_adm,
            json_body={
                "tenant_id": "t_ent",
                "grants": [
                    {
                        "kb_id": "kb_wh_pruned",
                        "table_fqn": "prod.fin.invoices",
                        "acl_groups": ["finance_secret"],
                    }
                ],
            },
        )
        assert code_acl_rev == 200
        code_q2, q2 = await _asgi_request(
            app,
            "POST",
            "/v1/rag/query",
            headers=hdr_r,
            json_body={"tenant_id": "t_ent", "query": "What is in prod.fin.invoices secret_audit_code_42?"},
        )
        assert code_q2 == 200
        assert "secret_audit_code_42" not in str(q2.get("chunk_contexts", []))

        # --- Upgrade 5: Amazon Neptune Strict OpenCypher 9 Dialect Compliance ---
        neptune = NeptuneOpenCypherGraphAdapter(
            endpoint_url="https://neptune-verify.local:8182", region_name="us-east-1"
        )
        emitted_queries: list[str] = []

        async def _record_cypher(query: str, params: dict[str, Any] | None = None):
            emitted_queries.append(query)
            if "count(n) AS cnt" in query:
                return [{"cnt": 2}]
            return []

        neptune._run_neptune_cypher = _record_cypher  # type: ignore[method-assign]
        await neptune.count_entities("t_nep")
        await neptune.get_entities_by_ids("t_nep", ["e1", "e2"])
        await neptune.search_entities_indexed("t_nep", "payments-svc-01", limit=5)
        await neptune.expand_k_hop_subgraph("t_nep", ["e1"], max_hops=2)
        await neptune.fetch_ego_subgraph("t_nep", ["e1"], max_hops=2)

        assert len(emitted_queries) >= 5
        forbidden_neo4j5_tokens = ("COUNT {", "CALL {", "elementId(", "apoc.", "CREATE TEXT INDEX")
        for q in emitted_queries:
            for bad in forbidden_neo4j5_tokens:
                assert bad not in q, f"Neo4j-5-only syntax `{bad}` leaked into Neptune OpenCypher query!"
        assert any("OPTIONAL MATCH (b)-[deg_r:KG_RELATION]-()" in q for q in emitted_queries)

        await svc.close()

    asyncio.run(_run())


def test_schema_to_domain_ontology_auto_hydration_and_schema_drift_sync(tmp_path: Any) -> None:
    """
    End-to-end verification of true Relational Schema-to-Domain-Ontology Induction & Auto-Hydration:
      1. Live database auto-hydration via saved `WarehouseConnectorConfig` (`POST /v1/catalog/connectors`
         & `POST /v1/catalog/connectors/{id}/sync`) against a real physical multi-table SQLite DB.
      2. Structural archetype classification:
         - `stg_raw_webhooks_tmp` -> `SKIPPED_STAGING` (excluded from domain TBox)
         - `dim_customers` (with `valid_from`/`valid_to`) -> `SCD_ENTITY` aligned with existing
           unstructured document TBox class `EnterpriseCustomer`!
         - `vip_customers` (shared PK referencing `dim_customers`) -> `VipCustomer --SUBCLASS_OF--> EnterpriseCustomer`
         - `customer_subscriptions` (composite PK of 2 FKs) -> `ASSOCIATED_VIA_CUSTOMER_SUBSCRIPTIONS` M:N relation
         - `fct_invoices` (undeclared `billed_to_customer_id` + `amount_usd`) -> `FACT_EVENT` `Invoice`,
           implicitly infers FK to `dim_customers`, and induces functional `BILLED_TO_CUSTOMER`!
      3. Cross-platform duplicate table merging & semantic-first priority via MCP `induce_ontology_from_schema`
         (Databricks `cust_master` + Snowflake/dbt `semantic_models` at confidence=0.99).
      4. Live DDL schema drift (`DROP TABLE` + `ALTER TABLE ADD COLUMN`) detected automatically on re-sync
         and via `run_scheduled_sync_cycle()`, retracting dropped table chunks & graph provenance!
    """
    import asyncio
    import sqlite3
    from enterprise_kg_fabric import (
        CatalogColumnSpec,
        CatalogTableSpec,
        WarehouseConnectorConfig,
    )

    db_path = tmp_path / "enterprise_erp.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE dim_customers (
            customer_id TEXT PRIMARY KEY,
            company_name TEXT NOT NULL,
            customer_tier TEXT,
            valid_from TEXT,
            valid_to TEXT
        );
        CREATE TABLE vip_customers (
            customer_id TEXT PRIMARY KEY,
            dedicated_tam TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id)
        );
        CREATE TABLE subscription_plans (
            plan_id TEXT PRIMARY KEY,
            plan_name TEXT NOT NULL
        );
        CREATE TABLE customer_subscriptions (
            customer_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            created_at TEXT,
            PRIMARY KEY (customer_id, plan_id),
            FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id),
            FOREIGN KEY (plan_id) REFERENCES subscription_plans(plan_id)
        );
        CREATE TABLE fct_invoices (
            invoice_id TEXT PRIMARY KEY,
            billed_to_customer_id TEXT NOT NULL,
            amount_usd DECIMAL(18,2) NOT NULL,
            created_at TEXT
        );
        CREATE TABLE stg_raw_webhooks_tmp (
            id TEXT PRIMARY KEY,
            payload TEXT
        );
        CREATE TABLE legacy_obsolete_ledger (
            ledger_id TEXT PRIMARY KEY,
            obsolete_marker_token_881 TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    async def _run() -> None:
        svc = EnterpriseKGOntologyService(
            min_kb_support_for_approval=1,
            min_chunk_support_for_approval=1,
            domain_pack="unified",
        )
        jwt_secret = "schema-ontology-auto-hydrate-jwt-secret-key-32b!!"
        app = create_kg_fabric_app(
            service=svc,
            auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=jwt_secret),
        )
        exp = int(time.time()) + 3600
        writer_jwt = create_hs256_jwt(
            {
                "sub": "data_architect",
                "tenant_id": "t_schema",
                "acl_groups": ["public"],
                "roles": ["reader", "writer"],
                "exp": exp,
            },
            jwt_secret,
        )
        hdr_w = {"Authorization": f"Bearer {writer_jwt}"}

        # 1. Seed unstructured SLA doc so TBox already has `EnterpriseCustomer`
        await svc.ingest_raw_documents(
            [
                RawDocumentInput(
                    doc_id="doc_sla_acme",
                    kb_id="kb_crm_docs",
                    tenant_id="t_schema",
                    domain_tag="crm",
                    title="Acme Enterprise SLA",
                    acl_groups=["public"],
                    content=(
                        "Enterprise customer Acme-Global-Bank signed SLA contract SLA-Platinum-01 "
                        "and relies on payment-router-01."
                    ),
                )
            ]
        )
        await svc.induce_and_align_ontology(tenant_id="t_schema")
        await svc.build_or_update_knowledge_graph(tenant_id="t_schema", incremental=True)

        # 2. Register saved WarehouseConnectorConfig & run initial auto-hydration + domain ontology induction
        conn_cfg = WarehouseConnectorConfig(
            connector_id="erp_sqlite",
            tenant_id="t_schema",
            kb_id="kb_erp_warehouse",
            platform="sqlite",
            catalog_name="erp_prod",
            schema_names=["main"],
            sqlite_path=str(db_path),
            induce_domain_ontology=True,
            include_staging_tables=False,
        )
        # Connectors name server-side secrets/files: a tenant writer must NOT be able to define one
        code_reg_w, _ = await _asgi_request(
            app, "POST", "/v1/catalog/connectors", headers=hdr_w, json_body=conn_cfg.model_dump()
        )
        assert code_reg_w == 403
        platform_admin_jwt = create_hs256_jwt(
            {"sub": "platform_ops", "tenant_id": "*", "acl_groups": ["public"], "roles": ["admin"], "exp": exp},
            jwt_secret,
        )
        hdr_pa = {"Authorization": f"Bearer {platform_admin_jwt}"}
        # ...and even a platform admin cannot point a connector at the service's own secrets
        code_env, _ = await _asgi_request(
            app,
            "POST",
            "/v1/catalog/connectors",
            headers=hdr_pa,
            json_body={
                **conn_cfg.model_dump(),
                "connector_id": "evil_pg",
                "platform": "postgres",
                "host_or_dsn_env": "PGVECTOR_DSN",
            },
        )
        assert code_env == 400
        code_reg, _ = await _asgi_request(
            app, "POST", "/v1/catalog/connectors", headers=hdr_pa, json_body=conn_cfg.model_dump()
        )
        assert code_reg == 200

        code_list, conn_list = await _asgi_request(
            app, "GET", "/v1/catalog/connectors", params={"tenant_id": "t_schema"}, headers=hdr_w
        )
        assert code_list == 200 and len(conn_list) == 1

        code_sync1, sync1 = await _asgi_request(
            app,
            "POST",
            "/v1/catalog/connectors/erp_sqlite/sync",
            params={"tenant_id": "t_schema"},
            headers=hdr_w,
        )
        assert code_sync1 == 200
        assert sync1["tables_crawled"] == 7
        assert len(sync1["tables_added"]) == 7
        assert sync1["domain_classes_induced"] >= 4
        assert sync1["implicit_fks_inferred"] >= 1

        # Verify rich domain TBox classes & semantic relations!
        tbox = await svc.load_or_get_tbox("t_schema")
        assert "EnterpriseCustomer" in tbox.classes  # dim_customers aligned into EnterpriseCustomer!
        assert "dim_customers" in tbox.classes["EnterpriseCustomer"].synonyms
        assert "VipCustomer" in tbox.classes
        assert "SubscriptionPlan" in tbox.classes
        assert "Invoice" in tbox.classes
        # Staging table & M:N join table MUST NOT become spurious domain classes!
        assert "StgRawWebhooksTmp" not in tbox.classes
        assert "RawWebhooksTmp" not in tbox.classes
        assert "CustomerSubscription" not in tbox.classes

        assert "BILLED_TO_CUSTOMER" in tbox.relations
        assert tbox.relations["BILLED_TO_CUSTOMER"].is_functional is True
        assert "EnterpriseCustomer" in tbox.relations["BILLED_TO_CUSTOMER"].range_classes
        assert "ASSOCIATED_VIA_CUSTOMER_SUBSCRIPTIONS" in tbox.relations
        assert "SUBCLASS_OF" in tbox.relations

        # 3. Cross-platform duplicate table merging + semantic-first priority via MCP `induce_ontology_from_schema`
        code_mcp, mcp_onto = await _asgi_request(
            app,
            "POST",
            "/v1/mcp/call",
            headers=hdr_w,
            json_body={
                "tool_name": "induce_ontology_from_schema",
                "arguments": {
                    "tenant_id": "t_schema",
                    "kb_id": "kb_databricks_crm",
                    "platform": "databricks",
                    "tables": [
                        CatalogTableSpec(
                            catalog_name="dbx_gold",
                            schema_name="crm",
                            table_name="cust_master",
                            columns=[
                                CatalogColumnSpec(name="cust_id", data_type="STRING", is_primary_key=True),
                                CatalogColumnSpec(name="legal_name", data_type="STRING", nullable=False),
                            ],
                        ).model_dump(),
                        CatalogTableSpec(
                            catalog_name="dbx_gold",
                            schema_name="sales",
                            table_name="dim_customers",
                            columns=[
                                CatalogColumnSpec(name="customer_id", data_type="STRING", is_primary_key=True),
                            ],
                        ).model_dump(),
                    ],
                    "semantic_models": [
                        {
                            "name": "orders_semantic",
                            "table": "fct_orders",
                            "description": "Certified MetricFlow Order semantic model",
                            "entities": [
                                {"name": "order", "type": "primary", "expr": "order_id"},
                                {"name": "customer", "type": "foreign", "expr": "customer_id"},
                            ],
                            "measures": [{"name": "net_gmv_usd"}],
                        }
                    ],
                },
            },
        )
        assert code_mcp == 200
        res_onto = mcp_onto["result"]
        assert res_onto["cross_platform_tables_merged"] >= 1
        assert "EnterpriseCustomer" in res_onto["aligned_with_existing_tbox_classes"]
        tbox2 = await svc.load_or_get_tbox("t_schema")
        assert "Order" in tbox2.classes and tbox2.classes["Order"].confidence == 0.99

        # 4. Mutate physical SQLite schema (DROP TABLE + ADD COLUMN) & verify drift detection + retraction!
        conn2 = sqlite3.connect(str(db_path))
        conn2.executescript(
            """
            DROP TABLE legacy_obsolete_ledger;
            ALTER TABLE dim_customers ADD COLUMN tax_vat_code TEXT;
            """
        )
        conn2.commit()
        conn2.close()

        code_sync2, sync2 = await _asgi_request(
            app,
            "POST",
            "/v1/catalog/connectors/erp_sqlite/sync",
            params={"tenant_id": "t_schema"},
            headers=hdr_w,
        )
        assert code_sync2 == 200
        assert "erp_prod.main.legacy_obsolete_ledger" in sync2["tables_dropped"]
        assert sync2["columns_added"].get("erp_prod.main.dim_customers") == ["tax_vat_code"]
        assert sync2["retracted_dropped_table_docs"] >= 1

        # Dropped table column `obsolete_marker_token_881` is completely retracted from search!
        code_q, q_after = await _asgi_request(
            app,
            "POST",
            "/v1/rag/query",
            headers=hdr_w,
            json_body={"tenant_id": "t_schema", "query": "Where is obsolete_marker_token_881?"},
        )
        assert code_q == 200
        assert "obsolete_marker_token_881" not in str(q_after.get("chunk_contexts", []))

        # 5. Scheduled sync cycle automatically runs enabled warehouse connectors too!
        cycle_summary = await svc.run_scheduled_sync_cycle(tenant_ids=["t_schema"])
        assert "erp_sqlite" in cycle_summary["tenants_synced"]["t_schema"]["connectors_synced"]

        await svc.close()

    asyncio.run(_run())


def test_sql_mining_skips_ctes_and_singularizer_keeps_ves_words() -> None:
    from enterprise_kg_fabric.catalog_ingestor import (
        DataPlatformCatalogIngestor,
        SqlQueryHistoryRecord,
        SqlQueryMiningRequest,
        WarehouseConnectorConfig,
        validate_connector_secret_refs,
    )
    from enterprise_kg_fabric.schema_ontology_inducer import RelationalSchemaOntologyInducer

    docs = DataPlatformCatalogIngestor.mine_sql_query_history(
        SqlQueryMiningRequest(
            tenant_id="t",
            queries=[
                SqlQueryHistoryRecord(
                    query_text=(
                        "WITH recent AS (SELECT * FROM p.s.orders WHERE d > 1) "
                        "SELECT * FROM recent r JOIN p.s.customers c ON r.customer_id = c.customer_id"
                    )
                ),
                # real BIRD query shape: recursive CTE with a column list
                SqlQueryHistoryRecord(
                    query_text=(
                        "WITH RECURSIVE split(item, rest) AS (SELECT '', x.d FROM p.s.expense x "
                        "UNION ALL SELECT rest, rest FROM split WHERE rest <> '') "
                        "SELECT s.item FROM split s JOIN p.s.budget b ON s.item = b.budget_id"
                    )
                ),
            ],
        )
    )
    assert ".recent" not in str(docs), "CTE alias must not become a physical table"
    assert ".split" not in str(docs), "recursive CTE alias must not become a physical table"

    assert RelationalSchemaOntologyInducer._singularize_word("archives") == "archive"
    assert RelationalSchemaOntologyInducer._singularize_word("shelves") == "shelf"

    validate_connector_secret_refs(
        WarehouseConnectorConfig(connector_id="ok", host_or_dsn_env="KG_FABRIC_CONN_ERP_DSN")
    )
    for bad in ("PGVECTOR_DSN", "KG_FABRIC_JWT_SECRET", "kg_fabric_conn_lower"):
        try:
            validate_connector_secret_refs(
                WarehouseConnectorConfig(connector_id="bad", token_or_password_env=bad)
            )
        except ValueError:
            continue
        raise AssertionError(f"env var name {bad!r} should be rejected")


async def test_databricks_crawler_follows_pagination_and_oauth(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real Unity Catalog crawler against a paginated fake: every page must be read."""
    import httpx

    from enterprise_kg_fabric.catalog_ingestor import DataPlatformCatalogIngestor

    names = [f"t_{i:02d}" for i in range(7)]
    calls = {"token": 0, "tables": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oidc/v1/token":
            calls["token"] += 1
            return httpx.Response(200, json={"access_token": "tok"})
        assert request.headers["authorization"] == "Bearer tok"
        start = int(request.url.params.get("page_token") or 0)
        if request.url.path.endswith("/schemas"):
            return httpx.Response(200, json={"schemas": [{"name": "sales"}, {"name": "information_schema"}]})
        calls["tables"] += 1
        page = [
            {
                "name": n,
                "catalog_name": "prod",
                "schema_name": "sales",
                "columns": [{"name": "id", "type_text": "BIGINT", "nullable": False}],
                "table_constraints": [{"primary_key_constraint": {"name": "pk", "child_columns": ["id"]}}],
            }
            for n in names[start : start + 3]
        ]
        body: dict[str, Any] = {"tables": page}
        if start + 3 < len(names):
            body["next_page_token"] = str(start + 3)
        return httpx.Response(200, json=body)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    specs = await DataPlatformCatalogIngestor.fetch_databricks_unity_catalog(
        host="https://sim.cloud.databricks.test", catalog_name="prod", client_id="cid", client_secret="sec"
    )
    assert sorted(s.table_name for s in specs) == names, "tables beyond the first page were dropped"
    assert calls == {"token": 1, "tables": 3}
    assert all(s.columns[0].is_primary_key for s in specs)


async def test_snowflake_crawler_reads_primary_and_foreign_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real Snowflake crawler against a stub driver: keys come from SHOW, not INFORMATION_SCHEMA."""
    import sys
    import types

    from enterprise_kg_fabric.catalog_ingestor import DataPlatformCatalogIngestor

    class _Cur:
        rows: list[dict[str, Any]] = []

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            base = {"TABLE_CATALOG": "DW", "TABLE_SCHEMA": "SALES"}
            if "INFORMATION_SCHEMA.TABLES" in sql:
                self.rows = [{**base, "TABLE_NAME": t, "TABLE_TYPE": "BASE TABLE"} for t in ("ORDERS", "CUSTOMERS")]
            elif "INFORMATION_SCHEMA.COLUMNS" in sql:
                self.rows = [
                    {**base, "TABLE_NAME": "ORDERS", "COLUMN_NAME": "ORDER_ID", "DATA_TYPE": "NUMBER", "IS_NULLABLE": "NO"},
                    {**base, "TABLE_NAME": "ORDERS", "COLUMN_NAME": "CUSTOMER_ID", "DATA_TYPE": "NUMBER", "IS_NULLABLE": "YES"},
                    {**base, "TABLE_NAME": "CUSTOMERS", "COLUMN_NAME": "CUSTOMER_ID", "DATA_TYPE": "NUMBER", "IS_NULLABLE": "NO"},
                ]
            elif sql.startswith("SHOW PRIMARY KEYS"):
                self.rows = [
                    {"database_name": "DW", "schema_name": "SALES", "table_name": "ORDERS", "column_name": "ORDER_ID"},
                    {"database_name": "DW", "schema_name": "SALES", "table_name": "CUSTOMERS", "column_name": "CUSTOMER_ID"},
                ]
            elif sql.startswith("SHOW IMPORTED KEYS"):
                self.rows = [
                    {
                        "pk_database_name": "DW", "pk_schema_name": "SALES", "pk_table_name": "CUSTOMERS",
                        "pk_column_name": "CUSTOMER_ID", "fk_database_name": "DW", "fk_schema_name": "SALES",
                        "fk_table_name": "ORDERS", "fk_column_name": "CUSTOMER_ID", "fk_name": "FK_ORDERS_CUSTOMER",
                    }
                ]

        def fetchall(self) -> list[dict[str, Any]]:
            return self.rows

        def close(self) -> None:
            return None

    class _Conn:
        def cursor(self, _cls: Any = None) -> _Cur:
            return _Cur()

        def close(self) -> None:
            return None

    mod = types.ModuleType("snowflake.connector")
    mod.connect, mod.DictCursor = (lambda **kw: _Conn()), object  # type: ignore[attr-defined]
    pkg = types.ModuleType("snowflake")
    pkg.connector = mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "snowflake", pkg)
    monkeypatch.setitem(sys.modules, "snowflake.connector", mod)

    specs = {
        s.table_name: s
        for s in await DataPlatformCatalogIngestor.fetch_snowflake_catalog(
            account="acct", user="svc", database="DW", password="pw"
        )
    }
    assert {c.name for c in specs["ORDERS"].columns if c.is_primary_key} == {"ORDER_ID"}
    fk = specs["ORDERS"].foreign_keys[0]
    assert (fk.from_column, fk.to_table, fk.to_column) == ("CUSTOMER_ID", "DW.SALES.CUSTOMERS", "CUSTOMER_ID")


async def test_background_hydration_is_batched_and_resumes_after_a_crash() -> None:
    """First-time graph hydration runs in batches; a crash loses one batch, and the next job resumes."""
    import asyncio

    from enterprise_kg_fabric import EnterpriseKGOntologyService
    from enterprise_kg_fabric.models import SyncJobStatus

    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    svc.build_batch_chunks = 2
    docs = [
        RawDocumentInput(
            doc_id=f"d{i}", kb_id="kb1", tenant_id="t_batch", domain_tag="sre", title=f"t{i}",
            content=f"payment-router-{i:02d} depends on ledger-db-{i:02d}.",
        )
        for i in range(5)
    ]
    total = len(await svc.ingest_raw_documents(docs))
    assert total == 5

    async def wait(job_id: str):
        for _ in range(200):
            job = await svc.get_sync_job_async(job_id)
            if job.status not in (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING):
                return job
            await asyncio.sleep(0.02)
        raise AssertionError("job did not finish")

    real_build = svc.build_or_update_knowledge_graph
    calls = {"n": 0}

    async def crash_on_second_batch(*args: Any, **kwargs: Any):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated pod crash")
        return await real_build(*args, **kwargs)

    svc.build_or_update_knowledge_graph = crash_on_second_batch  # type: ignore[method-assign]
    crashed = await wait((await svc.submit_async_build_job(tenant_id="t_batch")).job_id)
    assert crashed.status == SyncJobStatus.FAILED and crashed.chunks_done == 2, "first batch must be kept"

    svc.build_or_update_knowledge_graph = real_build  # type: ignore[method-assign]
    resumed = await wait((await svc.submit_async_build_job(tenant_id="t_batch")).job_id)
    assert resumed.status == SyncJobStatus.COMPLETED
    assert resumed.chunks_done == total - 2, "the resumed job must not redo the finished batch"
    assert resumed.batches_done == 2
    assert len(await svc.graph_store.get_all_edges("t_batch", active_only=True)) == 5


def test_anthropic_provider_extracts_with_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Anthropic provider path, against a stub client (no network, no key)."""
    from types import SimpleNamespace

    from enterprise_kg_fabric.llm_extractor import (
        StructuredLLMExtractorAdapter,
        _LLMStructuredExtractionPayload,
        _LLMStructuredTriple,
    )
    from enterprise_kg_fabric.models import (
        EnterpriseCompiledTBox,
        OntologyClassDef,
        OntologyRelationDef,
        UpperOntologyCategory,
        VectorChunkRecord,
    )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.delenv("KG_FABRIC_LLM_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    seen: dict[str, Any] = {}

    class _Messages:
        def parse(self, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=700, output_tokens=150),
                parsed_output=_LLMStructuredExtractionPayload(
                    triples=[
                        _LLMStructuredTriple(
                            subject="payment-router-01",
                            subject_class="Service",
                            predicate="DEPENDS_ON",
                            object="ledger-db-01",
                            object_class="Database",
                            evidence_quote="payment-router-01 depends on ledger-db-01.",
                        )
                    ]
                ),
            )

        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=0, output_tokens=0),
                content=[
                    SimpleNamespace(
                        type="text",
                        text=direction_answers(str(kwargs["messages"][0]["content"]))
                        or '{"verdicts": [{"index": 0, "verdict": "supports"}]}',
                    )
                ],
            )

    llm = StructuredLLMExtractorAdapter(provider="anthropic", use_live_llm=True)
    llm._anthropic = SimpleNamespace(messages=_Messages())
    assert llm.active_backend == "anthropic:claude-haiku-5-5"

    tbox = EnterpriseCompiledTBox(
        tenant_id="t",
        classes={
            n: OntologyClassDef(class_name=n, upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET)
            for n in ("Service", "Database")
        },
        relations={"DEPENDS_ON": OntologyRelationDef(predicate="DEPENDS_ON")},
    )
    res = llm.extract_from_chunk(
        VectorChunkRecord(chunk_id="c1", kb_id="kb", doc_id="d", text="payment-router-01 depends on ledger-db-01."),
        tbox,
    )
    assert [(t.subject_name, t.predicate, t.object_name) for t in res.triples] == [
        ("payment-router-01", "DEPENDS_ON", "ledger-db-01")
    ]
    assert seen["model"] == "claude-haiku-5-5" and "temperature" not in seen
    assert "Allowed Classes" in seen["system"] and seen["messages"][0]["content"].startswith("Text:")
    assert llm.llm_usage == {"calls": 3, "input_tokens": 700, "output_tokens": 150}

    # "auto" must never pick Anthropic just because a key is present in the environment
    assert StructuredLLMExtractorAdapter(provider="auto", use_live_llm=True).active_backend == (
        "deterministic_llamaindex_extractor"
    )


async def test_rows_deleted_at_source_are_retracted_with_a_safety_limit() -> None:
    """Chunks missing at the source leave the store and the graph; a suspiciously large gap is refused."""
    from enterprise_kg_fabric import EnterpriseKGOntologyService

    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    chunks = await svc.ingest_raw_documents([
        RawDocumentInput(doc_id=f"d{i}", kb_id="kb1", tenant_id="t_del", domain_tag="payments", title=f"d{i}",
                         content=f"The Service{i} component depends on Database{i} and is owned by Team{i}.")
        for i in range(4)
    ])
    await svc.build_or_update_knowledge_graph(tenant_id="t_del", incremental=False)
    kb = (await svc.vector_store.list_registered_kbs("t_del"))[0]
    entities_before = await svc.graph_store.count_entities("t_del")
    assert entities_before > 0

    async def missing_three(_kb, page_size: int = 10_000):
        return [c.chunk_id for c in chunks[:3]]

    svc.vector_store.find_deleted_source_chunk_ids = missing_three
    refused = await svc.retract_rows_deleted_at_source("t_del", kb)
    assert refused["refused"] and refused["retracted"] == 0
    assert await svc.vector_store.count_kb_chunks("kb1", tenant_id="t_del") == 4, "nothing removed over the limit"

    async def missing_one(_kb, page_size: int = 10_000):
        return [chunks[0].chunk_id]

    svc.vector_store.find_deleted_source_chunk_ids = missing_one
    done = await svc.retract_rows_deleted_at_source("t_del", kb)
    assert done["retracted"] == 1 and not done["refused"]
    assert await svc.vector_store.count_kb_chunks("kb1", tenant_id="t_del") == 3
    assert await svc.graph_store.count_entities("t_del") < entities_before
    for ent in (await svc.graph_store.get_all_entities("t_del")).values():
        assert chunks[0].chunk_id not in ent.source_chunk_ids


async def test_warehouse_connectors_survive_a_restart(tmp_path) -> None:
    """Connector definitions live in the store, so a new service instance still has them."""
    import sqlite3

    from enterprise_kg_fabric import EnterpriseKGOntologyService
    from enterprise_kg_fabric.catalog_ingestor import WarehouseConnectorConfig

    db = tmp_path / "erp.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    await svc.register_warehouse_connector(
        WarehouseConnectorConfig(connector_id="erp", tenant_id="t_conn", platform="sqlite", sqlite_path=str(db))
    )
    await svc.sync_warehouse_connector("t_conn", "erp", auto_build_graph=False)

    restarted = EnterpriseKGOntologyService(
        vector_store=svc.vector_store, graph_store=svc.graph_store,
        min_kb_support_for_approval=1, min_chunk_support_for_approval=1,
    )
    saved = await restarted.list_warehouse_connectors("t_conn")
    assert [c.connector_id for c in saved] == ["erp"]
    assert saved[0].last_schema_snapshot, "the schema snapshot used for drift detection is kept too"
    assert await restarted.list_warehouse_connectors("t_other") == []
    assert await restarted.delete_warehouse_connector("t_conn", "erp")
    assert await svc.list_warehouse_connectors("t_conn") == []


def test_llm_placeholder_and_invented_entities_are_not_turned_into_facts() -> None:
    """Facts whose endpoints are placeholders or absent from the passage are dropped (seen with a 7B local model)."""
    from enterprise_kg_fabric.llm_extractor import _is_grounded_entity_name

    text = "the b reactor at hanford was part of the manhattan project."
    assert _is_grounded_entity_name("B Reactor", text) and _is_grounded_entity_name("Manhattan Project", text)
    for junk in ("not explicitly mentioned", "Unknown", "N/A", "", "Eiffel Tower", "x" * 200):
        assert not _is_grounded_entity_name(junk, text), junk


def test_extraction_prompt_explains_the_ontology_to_the_model() -> None:
    """The model is told what each predicate means and which classes it joins, not just its name."""
    from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
    from enterprise_kg_fabric.models import EnterpriseCompiledTBox, OntologyClassDef, OntologyRelationDef

    tbox = EnterpriseCompiledTBox(
        classes={
            "Organization": OntologyClassDef(class_name="Organization", upper_category=UpperOntologyCategory.ACTOR_OR_ORG, description="A company or agency."),
            "Location": OntologyClassDef(class_name="Location", upper_category=UpperOntologyCategory.LOCATION_OR_REGION),
        },
        relations={
            "ORG_BASED_IN": OntologyRelationDef(predicate="ORG_BASED_IN", domain_classes=["Organization"], range_classes=["Location"], description="Where the organization has its seat."),
            "RELATED_TO": OntologyRelationDef(predicate="RELATED_TO"),
        },
    )
    brief = StructuredLLMExtractorAdapter._ontology_brief(tbox)
    assert "- Organization: A company or agency." in brief and "- Location\n" in brief
    assert "- ORG_BASED_IN (Organization -> Location): Where the organization has its seat." in brief
    assert "- RELATED_TO (any -> any)" in brief


