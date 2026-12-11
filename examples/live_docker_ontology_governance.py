"""
Live check of ontology proposals, blast radius and relinking on real Postgres 16 + Neo4j 5.

    docker compose up -d --wait
    python examples/live_docker_ontology_governance.py

Runs the service as the least-privilege `NOBYPASSRLS` role, under fresh tenant ids, and purges
them at the end. Exits non-zero on the first failed check.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

import asyncpg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprise_kg_fabric import (  # noqa: E402
    AuthPrincipal,
    DataContractIngestionRequest,
    EnterpriseKGOntologyService,
    KGEntityNode,
    KGRelationEdge,
    MergeOntologyProposalRequest,
    Neo4jOpenCypherGraphAdapter,
    OntologyBlastRadiusRequest,
    OntologyClassDef,
    PostgresPgVectorStoreAdapter,
    SemanticFeatureHashEmbeddingProvider,
    UpperOntologyCategory,
    compute_blast_radius_from_graph,
    reset_current_principal,
    set_current_principal,
)
from enterprise_kg_fabric.ontology_governance import (  # noqa: E402
    CreateOntologyProposalRequest,
    OntologyProposalEdits,
)

PG = f"{os.getenv('PGHOST', '127.0.0.1')}:{os.getenv('PGPORT', '5434')}/{os.getenv('PGDATABASE', 'enterprise_kg_fabric')}"
ADMIN_DSN = f"postgresql://{os.getenv('KG_FABRIC_PG_USER', 'kg_admin')}:{os.getenv('KG_FABRIC_PG_PASS', 'local_dev_only')}@{PG}"
APP_ROLE, APP_PASS = "kg_app_user", os.getenv("KG_FABRIC_APP_ROLE_PASSWORD") or f"rls_{secrets.token_hex(8)}"
APP_DSN = f"postgresql://{APP_ROLE}:{APP_PASS}@{PG}"
NEO4J = (os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688"), "neo4j", os.getenv("KG_FABRIC_NEO4J_PASS", "local_dev_only"))
DECOYS = int(os.getenv("KG_FABRIC_DECOY_ENTITIES", "20000"))

RUN = uuid.uuid4().hex[:6]
T, T_OTHER = f"t_gov_{RUN}", f"t_gov_other_{RUN}"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        raise SystemExit(f"FAILED: {name} {detail}")


async def as_(p: AuthPrincipal, coro_fn):  # type: ignore[no-untyped-def]
    tok = set_current_principal(p)
    try:
        return await coro_fn()
    finally:
        reset_current_principal(tok)


def contract(cat: str) -> dict:
    return {
        "dataContractSpecification": "1.1.0", "id": f"dc_{cat}",
        "info": {"title": cat, "version": "1.0.0", "owner": f"{cat}-team"},
        "models": {
            "customers": {"physicalName": f"{cat}.gold.customers", "fields": {
                "customer_id": {"type": "VARCHAR", "primaryKey": True},
                "name": {"type": "VARCHAR", "required": True}}},
            "orders": {"physicalName": f"{cat}.gold.orders", "fields": {
                "order_id": {"type": "VARCHAR", "primaryKey": True},
                "customer_id": {"type": "VARCHAR", "required": True, "references": "customers.customer_id"}}},
        },
    }


async def main() -> None:
    emb = SemanticFeatureHashEmbeddingProvider(default_dim=256)
    admin_store = PostgresPgVectorStoreAdapter(dsn=ADMIN_DSN, embedding_provider=emb, canonical_dim=256)
    await admin_store.migrate_schema_and_rls(app_role_name=APP_ROLE, app_role_password=APP_PASS)
    await admin_store.close()

    neo = Neo4jOpenCypherGraphAdapter(uri=NEO4J[0], username=NEO4J[1], password=NEO4J[2])
    svc = EnterpriseKGOntologyService(
        vector_store=PostgresPgVectorStoreAdapter(dsn=APP_DSN, embedding_provider=emb, canonical_dim=256),
        graph_store=neo, embedding_provider=emb,
        min_kb_support_for_approval=1, min_chunk_support_for_approval=1,
    )
    admin = AuthPrincipal(subject="admin", tenant_id=T, roles=["admin", "writer", "reader"], acl_groups=["public", "finance"])
    pub = AuthPrincipal(subject="analyst", tenant_id=T, roles=["reader"], acl_groups=["public"])
    fin = AuthPrincipal(subject="fin", tenant_id=T, roles=["reader"], acl_groups=["public", "finance"])
    try:
        print(f"Tenant {T}: Postgres as {APP_ROLE} (NOBYPASSRLS), Neo4j {NEO4J[0]}")

        # 1. Contracts staged as proposals, then merged
        props = []
        for kb, acl, cat in (("kb_pub", ["public"], "sales"), ("kb_fin", ["finance"], "treasury")):
            rep = await as_(admin, lambda kb=kb, acl=acl, cat=cat: svc.ingest_data_contract(
                DataContractIngestionRequest(tenant_id=T, kb_id=kb, payload=contract(cat), default_acl_groups=acl)))
            props.append(rep.proposal_id)
        check("contracts staged as proposals", all(props))
        live_before = await svc.load_or_get_tbox(T)
        check("live TBox untouched before merge", "DataContract" not in live_before.classes)
        for pid in props:
            out = await as_(admin, lambda pid=pid: svc.merge_ontology_proposal(pid, MergeOntologyProposalRequest(tenant_id=T)))
            check(f"merge {pid}", out["status"] == "MERGED", f"{out['staged_chunks_created']} chunks")

        # 2. RLS on kg_ontology_proposals, as the app role in raw SQL
        conn = await asyncpg.connect(APP_DSN)
        try:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", T_OTHER)
                n_other = await conn.fetchval("SELECT count(*) FROM kg_ontology_proposals WHERE tenant_id = $1", T)
            check("RLS: other tenant reads 0 proposals", n_other == 0)
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", T)
                n_own = await conn.fetchval("SELECT count(*) FROM kg_ontology_proposals WHERE tenant_id = $1", T)
            check("RLS: own tenant reads its proposals", n_own == 2, str(n_own))
            try:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", T_OTHER)
                    await conn.execute(
                        "INSERT INTO kg_ontology_proposals (tenant_id, proposal_id, status, proposal_json) "
                        "VALUES ($1, 'evil', 'OPEN', '{}'::jsonb)", T)
                check("RLS: cross-tenant insert blocked", False)
            except asyncpg.exceptions.InsufficientPrivilegeError:
                check("RLS: cross-tenant insert blocked", True)
        finally:
            await conn.close()

        # 3. Decoy volume so a full-graph scan has real cost
        t0 = time.perf_counter()
        batch = 2000
        for start in range(0, DECOYS, batch):
            ents = [KGEntityNode(entity_id=f"{T}_log_{i}", tenant_id=T, canonical_name=f"log-{i}",
                                 ontology_class="LogEvent", upper_category=UpperOntologyCategory.PROCESS_OR_EVENT)
                    for i in range(start, min(start + batch, DECOYS))]
            edges = [KGRelationEdge(edge_id=f"{T}_e_{i}", tenant_id=T, source_entity_id=f"{T}_log_{i}",
                                    target_entity_id=f"{T}_log_{i - 1}", predicate="FOLLOWS")
                     for i in range(max(start, 1), min(start + batch, DECOYS))]
            await neo.upsert_entities_and_bitemporal_edges(T, ents, edges)
        print(f"  loaded {DECOYS} decoy entities in {time.perf_counter() - t0:.1f}s")

        # 4. Targeted subgraph gives the same reports as the full graph, on Neo4j
        tbox = await svc.load_or_get_tbox(T)
        t0 = time.perf_counter()
        full_e = await neo.get_all_entities(T)
        full_r = await neo.get_all_edges(T, active_only=True)
        full_load_s = time.perf_counter() - t0
        sub_times, mismatches, checked = [], [], 0
        for kind, names in (("CLASS", list(tbox.classes)), ("RELATION", list(tbox.relations))):
            for name in names:
                t0 = time.perf_counter()
                sub_e, sub_r = await svc._concept_usage(T, tbox, kind, name)
                sub_times.append(time.perf_counter() - t0)
                for acls in (None, ["public"], ["finance"]):
                    req = OntologyBlastRadiusRequest(tenant_id=T, concept_kind=kind, concept_name=name, caller_acl_groups=acls)
                    checked += 1
                    if compute_blast_radius_from_graph(req, tbox, sub_e, sub_r) != compute_blast_radius_from_graph(req, tbox, full_e, full_r):
                        mismatches.append((kind, name, acls))
        check("Neo4j subgraph report == full-graph report", not mismatches, f"{checked} reports, mismatches={mismatches[:3]}")
        sub_times.sort()
        print(f"  full load: {len(full_e)} entities / {len(full_r)} edges in {full_load_s * 1000:.0f} ms; "
              f"subgraph per concept: median {sub_times[len(sub_times) // 2] * 1000:.0f} ms, max {sub_times[-1] * 1000:.0f} ms")

        # 5. ACL filtering via the service
        cls = "Customer" if "Customer" in tbox.classes else next(c for c in tbox.classes if c.endswith("Customer"))
        br_pub = await as_(pub, lambda: svc.compute_ontology_blast_radius(OntologyBlastRadiusRequest(tenant_id=T, concept_kind="CLASS", concept_name=cls)))
        br_fin = await as_(fin, lambda: svc.compute_ontology_blast_radius(OntologyBlastRadiusRequest(tenant_id=T, concept_kind="CLASS", concept_name=cls)))
        check("public caller does not see treasury tables", not any(t.startswith("treasury.") for t in br_pub.affected_tables), str(br_pub.affected_tables))
        check("finance caller sees treasury tables", any(t.startswith("treasury.") for t in br_fin.affected_tables), str(br_fin.affected_tables))

        # 6. Retire an in-use class: blocked without relink, relinked in Neo4j and Postgres with it
        prop = await as_(admin, lambda: svc.create_ontology_proposal(CreateOntologyProposalRequest(
            tenant_id=T, title="Replace customer class", edits=OntologyProposalEdits(
                upsert_classes=[OntologyClassDef(class_name="EnterpriseCustomer", upper_category=UpperOntologyCategory.ACTOR_OR_ORG, description="Unified customer")],
                deprecate_classes=[cls]))))
        try:
            await as_(admin, lambda: svc.merge_ontology_proposal(prop.proposal_id, MergeOntologyProposalRequest(tenant_id=T)))
            check("deprecating an in-use class without relink is refused", False)
        except ValueError:
            check("deprecating an in-use class without relink is refused", True)
        n_before = sum(1 for e in (await neo.get_all_entities(T)).values() if e.ontology_class == cls)
        out = await as_(admin, lambda: svc.merge_ontology_proposal(prop.proposal_id, MergeOntologyProposalRequest(
            tenant_id=T, relink_classes={cls: "EnterpriseCustomer"})))
        ents_after = await neo.get_all_entities(T)
        check("Neo4j entities relinked", n_before > 0 and not any(e.ontology_class == cls for e in ents_after.values())
              and out["relinked_graph_items"] == n_before, f"{n_before} entities, relinked={out['relinked_graph_items']}")
        conn = await asyncpg.connect(ADMIN_DSN)
        try:
            pg_old = await conn.fetchval("SELECT count(*) FROM canonical_entity_embeddings WHERE tenant_id=$1 AND ontology_class=$2", T, cls)
            pg_new = await conn.fetchval("SELECT count(*) FROM canonical_entity_embeddings WHERE tenant_id=$1 AND ontology_class='EnterpriseCustomer'", T)
        finally:
            await conn.close()
        check("Postgres entity index relinked", pg_old == 0 and pg_new > 0, f"old={pg_old} new={pg_new}")
        check("old name resolves to the new class", (await svc.load_or_get_tbox(T)).resolve_class(cls) == "EnterpriseCustomer")

        # 7. OSI export is ACL-filtered
        y_pub = await as_(pub, lambda: svc.export_ontology_osi_yaml(T))
        y_fin = await as_(fin, lambda: svc.export_ontology_osi_yaml(T))
        import yaml

        def _fqns(y: str) -> list[str]:
            return sorted(t["asset_fqn"] for t in (yaml.safe_load(y).get("tables") or []))

        check("OSI export hides treasury from public caller", not any(f.startswith("treasury.") for f in _fqns(y_pub)), str(_fqns(y_pub)))
        check("OSI export shows treasury to finance caller", any(f.startswith("treasury.") for f in _fqns(y_fin)), str(_fqns(y_fin)))
        leaks = [ln.strip() for ln in y_pub.splitlines() if "treasury" in ln]
        check("public OSI export mentions no treasury asset anywhere", not leaks, str(leaks[:5]))

        # 8. OKF v0.2 bundle stage -> merge -> cross-plane bridge -> ABAC-filtered OKF export on live PG16 + Neo4j
        from enterprise_kg_fabric import OKFBundleIngestionRequest

        okf_prop = await as_(admin, lambda: svc.ingest_okf_bundle(
            OKFBundleIngestionRequest(tenant_id=T, kb_id="kb_okf_live", builtin_bundle="payments_sre")))
        check("OKF starter bundle staged as proposal", okf_prop.staged_as_proposal and bool(okf_prop.proposal_id))
        await as_(admin, lambda: svc.merge_ontology_proposal(okf_prop.proposal_id, MergeOntologyProposalRequest(tenant_id=T)))  # type: ignore[arg-type]
        await as_(admin, lambda: svc.ingest_okf_bundle(OKFBundleIngestionRequest(
            tenant_id=T, kb_id="kb_okf_mixed", stage_as_proposal=False, default_acl_groups=["public", "finance"],
            files={
                "index.md": '---\nokf_version: "0.2"\nid: okf_mixed\ntitle: Mixed ACL Bundle\n---\n',
                "services/pub-caller.md": "---\ntype: PaymentService\ntitle: pub-caller\nrelations:\n  - type: settles_into\n    target: ../ledgers/fin-secret-ledger.md\n---\n# pub-caller\n",
                "ledgers/fin-secret-ledger.md": "---\ntype: SettlementLedger\ntitle: fin-secret-ledger\nacl_groups: [finance]\n---\n# fin-secret-ledger\n",
            })))
        okf_pub = await as_(pub, lambda: svc.export_ontology_okf_bundle(T))
        okf_fin = await as_(fin, lambda: svc.export_ontology_okf_bundle(T))
        okf_pub_all = "\n".join(okf_pub.files.values())
        okf_fin_all = "\n".join(okf_fin.files.values())
        check("OKF export contains PaymentService & hides treasury/restricted nodes from public caller",
              "payment-router-01" in okf_pub_all and "treasury" not in okf_pub_all
              and "fin-secret-ledger" not in okf_pub_all and "fin-secret-ledger" in okf_fin_all
              and "treasury.gold.orders" in okf_fin_all)
    finally:
        await svc.purge_tenant(T)
        conn = await asyncpg.connect(ADMIN_DSN)
        try:
            left = await conn.fetchval("SELECT count(*) FROM kg_ontology_proposals WHERE tenant_id=$1", T)
        finally:
            await conn.close()
        async with neo._get_driver().session() as s:
            await s.run("MATCH (n:Entity {tenant_id: $t}) DETACH DELETE n", t=T)
        await svc.close()
    check("purge leaves 0 proposal rows", left == 0)
    print(f"\n{sum(ok for _, ok, _ in results)}/{len(results)} checks passed")


if __name__ == "__main__":
    asyncio.run(main())
