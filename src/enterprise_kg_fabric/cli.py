from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Sequence

from .api import API_VERSION
from .auth import AuthConfig, AuthMode


def _is_non_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    return normalized not in {"127.0.0.1", "localhost", "::1"}


def validate_serve_security(
    host: str,
    auth_config: AuthConfig,
    allow_unauthenticated: bool = False,
) -> None:
    """
    Prevents accidentally exposing an unauthenticated KG Fabric API/MCP server on a
    public/network interface (`0.0.0.0`, `::`, etc.) unless explicitly acknowledged.
    Note: Secrets (`KG_FABRIC_JWT_SECRET`, `KG_FABRIC_API_KEYS`) are configured strictly
    via environment variables, never CLI flags, to prevent exposure in `ps` / `top`.
    """
    env_override = os.getenv("KG_FABRIC_ALLOW_UNAUTHENTICATED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if (
        _is_non_loopback_host(host)
        and auth_config.mode == AuthMode.NONE
        and not (allow_unauthenticated or env_override)
    ):
        raise SystemExit(
            "REFUSING TO START: Binding to non-loopback host "
            f"'{host}' with KG_FABRIC_AUTH_MODE=none is unsafe.\n"
            "Configure KG_FABRIC_AUTH_MODE=api_key (with KG_FABRIC_API_KEYS) or "
            "KG_FABRIC_AUTH_MODE=jwt (with KG_FABRIC_JWT_SECRET >= 32 bytes), OR pass "
            "--allow-unauthenticated / KG_FABRIC_ALLOW_UNAUTHENTICATED=true for isolated networks."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-fabric",
        description="Enterprise Multi-KB Automated Ontology & Knowledge Graph Fabric CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. `kg-fabric serve`
    p_serve = sub.add_parser(
        "serve",
        help="Run the co-hosted FastAPI REST + MCP HTTP server",
    )
    p_serve.add_argument("--host", default=os.getenv("KG_FABRIC_HOST", "127.0.0.1"))
    p_serve.add_argument("--port", type=int, default=int(os.getenv("KG_FABRIC_PORT", "8080")))
    p_serve.add_argument("--workers", type=int, default=int(os.getenv("UVICORN_WORKERS", "1")))
    p_serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Explicitly allow binding non-loopback interfaces with KG_FABRIC_AUTH_MODE=none",
    )
    p_serve.add_argument(
        "--enable-sync-worker",
        action="store_true",
        help="Enable built-in multi-replica-safe background incremental CDC sync worker",
    )
    p_serve.add_argument(
        "--sync-interval-sec",
        type=float,
        default=float(os.getenv("KG_FABRIC_SYNC_INTERVAL_SEC", "300")),
        help="Background incremental sync interval in seconds (default: 300)",
    )
    p_serve.add_argument(
        "--warmup",
        action="store_true",
        help="Eagerly warm registered embedding models and Neo4j topic cluster caches before serving traffic",
    )
    p_serve.add_argument(
        "--role",
        choices=["all", "ingestion", "governance", "query"],
        default=os.getenv("KG_FABRIC_SERVICE_ROLE", "all"),
        help="Bounded-context service role to mount for independent horizontal scaling (default: all)",
    )

    # 1b. `kg-fabric worker`
    p_work = sub.add_parser(
        "worker",
        help="Run queued background jobs (builds, topic clusters, source syncs) apart from the web servers",
    )
    p_work.add_argument("--parallel", type=int, default=int(os.getenv("KG_FABRIC_WORKER_PARALLEL", "1")), help="Jobs of different tenants at the same time (default: 1)")
    p_work.add_argument("--once", action="store_true", help="Stop when the queue is empty, for a CronJob")
    p_work.add_argument("--sync-interval-sec", type=float, default=0.0, help="Also sync all sources this often (default: 0, off)")

    # 2. `kg-fabric mcp`
    p_mcp = sub.add_parser(
        "mcp",
        help="Run the standalone FastMCP server (stdio or streamable-http)",
    )
    p_mcp.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport mode (default: stdio for Claude Desktop / Cursor / Windsurf / ADK)",
    )

    # 3. `kg-fabric init-db` & `kg-fabric migrate-db`
    for cmd_name, help_txt in (
        ("init-db", "Initialize PostgreSQL pgvector schema (registry, watermarks, TBox, jobs, DLQ, RLS)"),
        ("migrate-db", "Idempotently upgrade PostgreSQL schema, acl_groups, RLS policies, and optional NOBYPASSRLS role"),
    ):
        p_db = sub.add_parser(cmd_name, help=help_txt)
        p_db.add_argument(
            "--app-role",
            default=os.getenv("KG_FABRIC_APP_ROLE", ""),
            help="Optional least-privilege PostgreSQL role name (NOBYPASSRLS). Password read from KG_FABRIC_APP_ROLE_PASSWORD env var.",
        )

    # 4. `kg-fabric extract` (Stateless file/folder extraction + verification + universal serializer)
    p_ext = sub.add_parser(
        "extract",
        help="Extract a file or folder into a quote-verified Knowledge Graph in any output format",
    )
    p_ext.add_argument("target", help="Path to file or directory to extract")
    p_ext.add_argument(
        "--verifier",
        choices=["exact", "fuzzy", "off"],
        default=os.getenv("KG_FABRIC_VERIFIER_MODE", "exact"),
        help="Proof-before-output quote verification mode (default: exact)",
    )
    p_ext.add_argument(
        "-f",
        "--format",
        dest="output_format",
        choices=[
            "property_graph",
            "jsonld",
            "turtle",
            "graphml",
            "neo4j_csv",
            "mermaid",
            "okf",
            "okf_zip",
        ],
        default="property_graph",
        help="Output graph/ontology serialization format (default: property_graph; use okf/okf_zip for OKF bundles)",
    )
    p_ext.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic zero-model extraction without calling an LLM API",
    )
    p_ext.add_argument(
        "--domain",
        default="general",
        help="Domain or domain/subdomain path tag (default: general)",
    )
    p_ext.add_argument(
        "-o",
        "--output",
        default="",
        help="Optional output file path (prints to stdout when omitted; required for neo4j_csv .zip)",
    )

    # 5. `kg-fabric repair-acls`
    p_rep = sub.add_parser(
        "repair-acls",
        help="Audit and retract/update synced chunks from existing pgvector KBs lacking valid source acl_groups",
    )
    p_rep.add_argument("--tenant", required=True, help="Tenant ID to audit/repair")
    p_rep.add_argument("--kb", default="", help="Optional single KB ID to audit/repair")
    p_rep.add_argument(
        "--apply",
        action="store_true",
        help="Apply retractions and ACL updates (defaults to dry-run report only)",
    )

    # 6. `kg-fabric import-page-metadata`
    p_imp = sub.add_parser(
        "import-page-metadata",
        help="Import Confluence/SharePoint page permissions & metadata JSONL into kg_page_metadata without re-embedding",
    )
    p_imp.add_argument("--tenant", required=True, help="Tenant ID owning the KB")
    p_imp.add_argument("--kb", required=True, help="Registered KB ID")
    p_imp.add_argument("--file", required=True, help="Path to JSONL file of page metadata records")

    # 7. `kg-fabric score-pages`
    p_sc = sub.add_parser(
        "score-pages",
        help="Assemble, classify, deduplicate, and score pages in a KB without an LLM",
    )
    p_sc.add_argument("--tenant", required=True, help="Tenant ID")
    p_sc.add_argument("--kb", default="", help="Optional single KB ID (scores all tenant KBs if omitted)")
    p_sc.add_argument("--questions", default="", help="Optional path to newline-delimited demand questions file")
    p_sc.add_argument("--out", required=True, help="Output CSV file path")

    p_ev = sub.add_parser(
        "eval-context",
        help="Score get_context on your own questions, without an LLM (format: see eval_context.py)",
    )
    p_ev.add_argument("--tenant", required=True, help="Tenant ID")
    p_ev.add_argument("--questions", required=True, help='JSON lines: {"q": ..., "answer": ... or null, "page": optional, "groups": optional}')
    p_ev.add_argument("--max-tokens", type=int, default=6000)
    p_ev.add_argument("--out", default="", help="Write every question with its result to this JSON file")
    p_ev.add_argument("--baseline", default="", help="Result of an earlier run (its --out file). Exit code 2 if this run is worse")
    p_ev.add_argument("--max-drop", type=float, default=0.0, help="Percentage points the share of right results may fall (default: 0)")

    # 8. `kg-fabric check-ontology` and `kg-fabric propose-ontology`
    p_chk = sub.add_parser(
        "check-ontology",
        help="Check a folder of ontology files (no database needed); exit code 1 if anything is wrong",
    )
    p_chk.add_argument("folder", help="Bundle folder with the ontology files")
    p_chk.add_argument("--turtle", default="", help="Also write the compiled OWL, SHACL and SKOS to this file")
    p_prop = sub.add_parser(
        "propose-ontology",
        help="List or write draft files for classes and relations that builds found and the folder does not define",
    )
    p_prop.add_argument("folder", help="Bundle folder with the ontology files")
    p_prop.add_argument("--tenant", required=True, help="Tenant ID")
    p_prop.add_argument("--write", action="store_true", help="Write the new files (default: only list them)")

    # 9. `kg-fabric version`
    sub.add_parser("version", help="Print installed kg-fabric version")

    return parser


def _run_async_cli(coro_fn: object) -> object:
    try:
        asyncio.get_running_loop()
        in_running_loop = True
    except RuntimeError:
        in_running_loop = False
    if in_running_loop:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(coro_fn())).result()  # type: ignore[operator]
    return asyncio.run(coro_fn())  # type: ignore[operator]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"enterprise-kg-ontology-fabric {API_VERSION}")
        return 0

    if args.command == "serve":
        auth_cfg = AuthConfig.from_env()
        validate_serve_security(
            host=args.host,
            auth_config=auth_cfg,
            allow_unauthenticated=args.allow_unauthenticated,
        )
        if args.enable_sync_worker:
            os.environ["KG_FABRIC_ENABLE_SYNC_WORKER"] = "true"
            os.environ["KG_FABRIC_SYNC_INTERVAL_SEC"] = str(args.sync_interval_sec)
        if args.warmup:
            os.environ["KG_FABRIC_WARMUP_ON_STARTUP"] = "true"
        if args.role:
            os.environ["KG_FABRIC_SERVICE_ROLE"] = args.role

        import inspect

        import uvicorn

        # A process that does not answer its parent is replaced, with every request it holds. The default of
        # 5 seconds is too short for a machine that is busy or short of memory.
        hang = {"timeout_worker_healthcheck": int(os.getenv("KG_FABRIC_WORKER_HANG_SEC", "60"))}
        uvicorn.run(
            "enterprise_kg_fabric.api:create_kg_fabric_app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            workers=args.workers,
            # Longer than the 60 seconds of usual load balancers. If the server closes an idle connection first,
            # the balancer can send a request into it, and the caller gets an error
            timeout_keep_alive=int(os.getenv("KG_FABRIC_KEEP_ALIVE_SEC", "75")),
            **(hang if set(hang) <= set(inspect.signature(uvicorn.run).parameters) else {}),
        )
        return 0

    if args.command == "worker":
        import signal

        from .service import EnterpriseKGOntologyService

        async def _work() -> int:
            svc = EnterpriseKGOntologyService.from_env()
            if args.sync_interval_sec > 0:
                svc.start_sync_worker(interval_sec=args.sync_interval_sec)
            task = asyncio.ensure_future(svc.ingestion.jobs.work(once=args.once, parallel=args.parallel))
            try:  # Kubernetes stops a pod with SIGTERM: give the running job back to the queue
                asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
            except NotImplementedError:  # Windows
                pass
            try:
                return await task
            except asyncio.CancelledError:
                return 0
            finally:
                await svc.close()

        print(f"Ran {_run_async_cli(_work)} job(s).")
        return 0

    if args.command == "eval-context":
        import json
        from pathlib import Path

        from .eval_context import compare_runs, read_questions, score_context
        from .service import EnterpriseKGOntologyService

        try:
            questions = read_questions(Path(args.questions))
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        async def _score() -> dict[str, object]:
            svc = EnterpriseKGOntologyService.from_env()
            try:
                return await score_context(svc, args.tenant, questions, args.max_tokens)
            finally:
                await svc.close()

        report = _run_async_cli(_score)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        for name, value in report.items():
            if name != "rows":
                print(f"{name}: {value}")
        for row in report["rows"]:
            if not row["ok"]:
                print(f"MISSED: {row['q']}")
        if args.baseline:
            try:
                before = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
                diff = compare_runs(before, report)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"ERROR: the baseline cannot be read: {exc}", file=sys.stderr)
                return 1
            print(f"Against the baseline: {diff['before']}% right then, {diff['now']}% now, on the same {diff['questions']} questions")
            for q in diff["broken"]:
                print(f"WORSE: {q}")
            for q in diff["fixed"]:
                print(f"BETTER: {q}")
            if diff["before"] - diff["now"] > args.max_drop:
                return 2
        return 0

    if args.command == "mcp":
        from .mcp_server import create_fastmcp_server
        from .service import EnterpriseKGOntologyService

        svc = EnterpriseKGOntologyService.from_env()
        try:
            fastmcp = create_fastmcp_server(svc)
        except ImportError:
            print(
                "ERROR: The optional `mcp` package is required for `kg-fabric mcp`.\n"
                'Install it with: pip install "enterprise-kg-ontology-fabric[mcp]"',
                file=sys.stderr,
            )
            return 1
        fastmcp.run(transport=args.transport)
        return 0

    if args.command in {"init-db", "migrate-db"}:
        from .adapters.pgvector_store import PostgresPgVectorStoreAdapter
        from .service import EnterpriseKGOntologyService

        svc = EnterpriseKGOntologyService.from_env()
        if not isinstance(svc.vector_store, PostgresPgVectorStoreAdapter):
            print(
                f"ERROR: Set PGVECTOR_DSN or PGHOST before running `kg-fabric {args.command}`.",
                file=sys.stderr,
            )
            return 1

        app_role = args.app_role.strip() or None
        app_role_pw = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD", "")

        async def _migrate() -> None:
            await svc.vector_store.migrate_schema_and_rls(  # type: ignore[attr-defined]
                app_role_name=app_role,
                app_role_password=app_role_pw,
            )
            await svc.close()

        asyncio.run(_migrate())
        msg = "PostgreSQL pgvector schema & RLS policies migrated successfully."
        if app_role:
            msg += f" Provisioned least-privilege NOBYPASSRLS role '{app_role}'."
        print(msg)
        return 0

    if args.command == "extract":
        import base64
        import json as _json
        from pathlib import Path

        from .models import KBSourceType, VectorKBRegistration
        from .multimodal_ingestor import MultimodalDocumentIngestor
        from .okf_bundles import OKFBundleIngestionRequest
        from .service import EnterpriseKGOntologyService

        target_path = Path(args.target)
        if not target_path.exists():
            print(f"ERROR: Target path does not exist: {target_path}", file=sys.stderr)
            return 1

        is_okf_zip_input = target_path.is_file() and target_path.suffix.lower() == ".zip"
        is_okf_dir_input = target_path.is_dir() and (target_path / "index.md").is_file()
        files: list[Path] = []
        if not (is_okf_zip_input or is_okf_dir_input):
            files = (
                [target_path]
                if target_path.is_file()
                else sorted(p for p in target_path.rglob("*") if p.is_file())
            )
            if not files:
                print(f"ERROR: No files found under: {target_path}", file=sys.stderr)
                return 1

        if args.offline:
            os.environ["KG_FABRIC_USE_LIVE_LLM"] = "false"
            os.environ["KG_FABRIC_EXTRACTOR"] = "builtin"
            os.environ.setdefault("KG_FABRIC_EMBEDDING_PROVIDER", "hash")

        # Stateless in-memory service (no Postgres/Neo4j required for `kg-fabric extract`!)
        saved_pg = os.environ.pop("PGVECTOR_DSN", None)
        saved_neo = os.environ.pop("NEO4J_URI", None)
        try:
            svc = EnterpriseKGOntologyService.from_env()
        finally:
            if saved_pg is not None:
                os.environ["PGVECTOR_DSN"] = saved_pg
            if saved_neo is not None:
                os.environ["NEO4J_URI"] = saved_neo
        if args.offline:
            svc.kg_extractor.use_live_llm = False

        async def _run_extract() -> tuple[str | bytes, str]:
            kb_id = "kb_cli_extract"
            if is_okf_zip_input:
                b64 = base64.b64encode(target_path.read_bytes()).decode("ascii")
                await svc.ingest_okf_bundle(
                    OKFBundleIngestionRequest(
                        tenant_id="cli_extract",
                        kb_id=kb_id,
                        domain_path="" if args.domain == "general" else args.domain,
                        zip_base64=b64,
                        stage_as_proposal=False,
                        auto_build_graph=True,
                    )
                )
            elif is_okf_dir_input:
                md_files = {
                    p.relative_to(target_path).as_posix(): p.read_text(encoding="utf-8")
                    for p in sorted(target_path.rglob("*.md"))
                    if p.is_file()
                }
                await svc.ingest_okf_bundle(
                    OKFBundleIngestionRequest(
                        tenant_id="cli_extract",
                        kb_id=kb_id,
                        domain_path="" if args.domain == "general" else args.domain,
                        files=md_files,
                        stage_as_proposal=False,
                        auto_build_graph=True,
                    )
                )
            else:
                await svc.register_vector_kb(
                    VectorKBRegistration(
                        kb_id=kb_id,
                        tenant_id="cli_extract",
                        domain_tag=args.domain,
                        source_type=KBSourceType.MANAGED_RAW_DOC_KB,
                        table_name="pgvec_cli_extract",
                        embedding_dim=svc.canonical_dim,
                    )
                )
                docs = [
                    MultimodalDocumentIngestor.parse_file_to_raw_document(
                        file_path=fp,
                        doc_id=f"doc_{idx}_{fp.stem}",
                        kb_id=kb_id,
                        tenant_id="cli_extract",
                        domain_tag=args.domain,
                    )
                    for idx, fp in enumerate(files)
                ]
                await svc.ingest_raw_documents(docs, native_kb_dim=svc.canonical_dim)
                if args.output_format in {"okf", "okf_zip"}:
                    await svc.induce_and_align_ontology(tenant_id="cli_extract")
                await svc.build_or_update_knowledge_graph(
                    tenant_id="cli_extract",
                    incremental=False,
                    verifier_mode=args.verifier,
                )
            out_data, media_type = await svc.export_knowledge_graph(
                tenant_id="cli_extract",
                fmt=args.output_format,
                include_held=True,
            )
            await svc.close()
            return svc.pii_redactor.mask_file(out_data), media_type

        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False
        if in_running_loop:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                payload, _ = pool.submit(lambda: asyncio.run(_run_extract())).result()
        else:
            payload, _ = asyncio.run(_run_extract())
        if args.output:
            out_file = Path(args.output)
            if (
                args.output_format == "okf"
                and isinstance(payload, str)
                and (out_file.is_dir() or not out_file.suffix)
            ):
                parsed_okf = _json.loads(payload)
                for rel_p, md_body in (parsed_okf.get("files") or {}).items():
                    dest = out_file / rel_p
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(str(md_body), encoding="utf-8")
            else:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(payload, bytes):
                    out_file.write_bytes(payload)
                else:
                    out_file.write_text(payload, encoding="utf-8")
        else:
            if isinstance(payload, bytes):
                sys.stdout.buffer.write(payload)
            else:
                print(payload)
        return 0

    if args.command == "repair-acls":
        import json as _json

        from .service import EnterpriseKGOntologyService

        svc = EnterpriseKGOntologyService.from_env()

        async def _run_repair() -> dict[str, object]:
            try:
                return await svc.repair_legacy_acls(
                    tenant_id=args.tenant,
                    kb_id=args.kb.strip() or None,
                    apply=bool(args.apply),
                )
            finally:
                await svc.close()

        rep_out = _run_async_cli(_run_repair)
        print(_json.dumps(rep_out, indent=2))
        return 0

    if args.command in {"check-ontology", "propose-ontology"}:
        from pathlib import Path

        folder = Path(args.folder)
        files = {
            p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(folder.rglob("*.md"))
            if not any(part.startswith(".") for part in p.relative_to(folder).parts)
        }
        from .ontology_files import check_ontology_files, compile_ontology_files, has_ontology_files

        if args.command == "check-ontology":
            problems = check_ontology_files(files)
            if not problems and not has_ontology_files(files):
                problems = [f"{folder}: no ontology files found."]
            for line in problems:
                print(line)
            if problems:
                print(f"{len(problems)} problem(s).")
                return 1
            if args.turtle:
                from .models import EnterpriseCompiledTBox
                from .ontology_inducer import OWLSHACLCompiler

                tbox = EnterpriseCompiledTBox(tenant_id="check")
                compile_ontology_files(files, tbox, "check", "check")
                Path(args.turtle).write_text(OWLSHACLCompiler.export_turtle(tbox), encoding="utf-8")
            print("The ontology files are fine.")
            return 0

        from .service import EnterpriseKGOntologyService

        svc = EnterpriseKGOntologyService.from_env()

        async def _run_propose() -> dict[str, dict[str, str] | list[str]]:
            try:
                return await svc.propose_ontology_files(args.tenant, files)
            finally:
                await svc.close()

        found = _run_async_cli(_run_propose)
        for path, text in found["files"].items():  # type: ignore[index]
            print(f"{'wrote' if args.write else 'new'}: {path}")
            if args.write:
                target = folder / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("x", encoding="utf-8", newline="\n") as fh:  # never overwrite
                    fh.write(text)
        for note in found["notes"]:  # type: ignore[index]
            print(f"note: {note}")
        return 0

    if args.command == "import-page-metadata":
        import json as _json
        from pathlib import Path

        from .models import ImportedPageMetadataRecord
        from .service import EnterpriseKGOntologyService

        jsonl_path = Path(args.file)
        if not jsonl_path.is_file():
            print(f"ERROR: Metadata JSONL file does not exist: {jsonl_path}", file=sys.stderr)
            return 1
        records: list[ImportedPageMetadataRecord] = []
        for lineno, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = _json.loads(stripped)
                if not isinstance(parsed, dict):
                    raise ValueError("JSONL line must be a JSON object.")
                parsed.setdefault("tenant_id", args.tenant)
                parsed.setdefault("kb_id", args.kb)
                records.append(ImportedPageMetadataRecord.model_validate(parsed))
            except Exception as exc:
                print(f"ERROR: {jsonl_path}:{lineno}: {exc}", file=sys.stderr)
                return 1

        svc = EnterpriseKGOntologyService.from_env()

        async def _run_import() -> dict[str, object]:
            try:
                return await svc.import_page_metadata(
                    tenant_id=args.tenant,
                    kb_id=args.kb,
                    records=records,
                )
            finally:
                await svc.close()

        out_rep = _run_async_cli(_run_import)
        print(_json.dumps(out_rep, indent=2))
        return 0

    if args.command == "score-pages":
        from pathlib import Path

        from .page_assembler import assemble_pages, page_text
        from .page_scorer import score_pages, write_page_scores_csv
        from .query_demand import demanded_pages
        from .service import EnterpriseKGOntologyService

        demand_qs: list[str] = []
        if args.questions.strip():
            q_path = Path(args.questions)
            if not q_path.is_file():
                print(f"ERROR: Demand questions file does not exist: {q_path}", file=sys.stderr)
                return 1
            demand_qs.extend(
                ln.strip() for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )

        svc = EnterpriseKGOntologyService.from_env()

        async def _run_score() -> int:
            try:
                kbs = await svc.vector_store.list_registered_kbs(tenant_id=args.tenant)
                target_kbs = [k for k in kbs if not args.kb.strip() or k.kb_id == args.kb.strip()]
                regs_by_id = {k.kb_id: k for k in target_kbs}
                all_chunks = []
                for kb in target_kbs:
                    chks = await svc.vector_store.fetch_kb_chunks(
                        kb.kb_id,
                        tenant_id=args.tenant,
                        resolve_reference_text=True,
                    )
                    all_chunks.extend(chks)
                pages, _ = assemble_pages(all_chunks, regs_by_id)
                demand_pages = await demanded_pages(svc.vector_store, args.tenant, pages)
                chunk_map = {c.chunk_id: c for c in all_chunks}
                texts = {f"{p.kb_id}::{p.page_id}": page_text(p, chunk_map) for p in pages}
                scores = score_pages(
                    pages,
                    texts,
                    demand_questions=demand_qs,
                    demand_pages=demand_pages,
                    embedding_provider=svc.embedding_provider,
                )
                titles = {(p.kb_id, p.page_id): p.title for p in pages}
                write_page_scores_csv(args.out, scores, titles_by_key=titles)
                return len(scores)
            finally:
                await svc.close()

        count = int(_run_async_cli(_run_score))  # type: ignore[arg-type]
        print(f"Scored {count} pages -> {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
