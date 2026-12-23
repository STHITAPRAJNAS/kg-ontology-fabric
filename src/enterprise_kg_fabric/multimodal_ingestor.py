from __future__ import annotations

import ast
import csv
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .models import (
    RawDocumentInput,
    normalize_ontology_class_name,
    normalize_ontology_predicate,
)

_CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".java", ".rs"}
_VTT_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)


def _ts_to_ms(hours: str | None, mins: str, secs: str, millis: str) -> int:
    h = int(hours) if hours else 0
    return ((h * 3600 + int(mins) * 60 + int(secs)) * 1000) + int(millis)


def _line_offset_table(text: str) -> list[int]:
    """Returns 0-based start char offset for each 1-based line (`offsets[line_no - 1]`)."""
    offsets = [0]
    for m in re.finditer(r"\n", text):
        offsets.append(m.end())
    return offsets


class MultimodalDocumentIngestor:
    """
    Hybrid zero-model + multimodal document ingestor:
      1. **Zero-Model Source Code AST Preprocessor** (`.py` via `ast.parse`; `.ts`/`.js`/`.go`/`.java`/`.rs`
         via structural declaration parsers) emitting `CodeModule`, `CodeClass`, `CodeFunction` entities
         and `DEFINES_CLASS`, `INHERITS_FROM`, `DEFINES_FUNCTION`, `DEFINES_METHOD`, `CALLS_FUNCTION`,
         `IMPORTS_MODULE` triples with exact `line_start..line_end`, `char_start..char_end`, and
         `symbol_path` provenance (`zero_model_parsed=True`, 0 LLM calls).
      2. **Zero-Model General Tabular Preprocessor** (`.csv`, `.tsv`, `.jsonl`, Markdown tables) mapping
         both known SRE/FinOps columns AND arbitrary domain table headers into grounded triples with
         exact `row_index` and `cell_ref` (`R{row}C{col}`) coordinates (`zero_model_parsed=True` on CSV/TSV).
      3. **Time-Coded Audio/Video Transcript Preprocessor** (`.vtt`, `.srt`, Whisper `.json`) preserving
         exact `media_t_start_ms..media_t_end_ms` timestamps on chunks and speaker utterances.
      4. **IBM Docling Layout & Page Coordinate Extractor** (`.pdf`, `.docx`, `.pptx`, `.xlsx`, images)
         preserving PDF page / PPTX slide markers (`<!-- page: N -->`).
    """

    @staticmethod
    def docling_available() -> bool:
        try:
            import docling  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def parse_file_to_raw_document(
        cls,
        file_path: str | Path,
        doc_id: str,
        kb_id: str,
        tenant_id: str = "enterprise_default",
        domain_tag: str = "general",
        acl_groups: list[str] | None = None,
    ) -> RawDocumentInput:
        path = Path(file_path)
        suffix = path.suffix.lower()
        acls = acl_groups or ["public"]

        # 1. Reuse IBM Docling for PDF / DOCX / PPTX / XLSX / Images when installed
        if suffix in {".pdf", ".docx", ".pptx", ".xlsx", ".png", ".jpg", ".jpeg"} and cls.docling_available():
            from docling.document_converter import DocumentConverter

            converter = DocumentConverter()
            result = converter.convert(str(path))
            markdown_text = cls._export_docling_with_page_markers(result.document, suffix=suffix)
            triples = cls.extract_triples_from_markdown_tables(markdown_text, table_title=path.stem)
            meta: dict[str, Any] = {"parser_engine": "ibm_docling", "structured_triples": triples}
            if suffix == ".pptx":
                meta["slide_number"] = 1
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.stem,
                source_uri=str(path),
                mime_type="text/markdown",
                content=markdown_text,
                acl_groups=acls,
                metadata=meta,
            )

        raw_text = path.read_text(encoding="utf-8", errors="ignore")

        # 2. Zero-Model Source Code AST / Structural Parsing
        if suffix in _CODE_SUFFIXES:
            summary_md, entities, triples = cls.parse_source_code_to_triples(
                raw_text, module_name=path.stem, language_hint=suffix.lstrip(".")
            )
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.name,
                source_uri=str(path),
                mime_type="text/x-source-code",
                content=raw_text if len(raw_text) <= 4000 else summary_md,
                acl_groups=acls,
                metadata={
                    "parser_engine": "zero_model_code_ast",
                    "zero_model_parsed": True,
                    "structured_entities": entities,
                    "structured_triples": triples,
                },
            )

        # 3. Zero-Model CSV / TSV Table Parsing (with cell coordinates)
        if suffix in {".csv", ".tsv"}:
            delim = "\t" if suffix == ".tsv" else ","
            md_table, triples = cls.parse_csv_to_markdown_and_triples(
                raw_text, delimiter=delim, table_title=path.stem, sheet_name=path.name
            )
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.stem,
                source_uri=str(path),
                mime_type="text/tab-separated-values" if suffix == ".tsv" else "text/csv",
                content=md_table,
                acl_groups=acls,
                metadata={
                    "parser_engine": "csv_table_ingestor",
                    "zero_model_parsed": True,
                    "sheet_name": path.name,
                    "structured_triples": triples,
                },
            )

        # 4. Time-Coded Audio/Video Transcripts (.vtt, .srt, or Whisper segment .json)
        if suffix in {".vtt", ".srt"} or (
            suffix == ".json" and '"segments"' in raw_text and '"start"' in raw_text
        ):
            clean_transcript, media_segments, speaker_triples = cls.parse_media_transcript(
                raw_text, fmt=suffix.lstrip("."), doc_title=path.stem
            )
            meta_t: dict[str, Any] = {
                "parser_engine": "media_transcript_ingestor",
                "media_segments": media_segments,
            }
            if speaker_triples:
                meta_t["structured_triples"] = speaker_triples
            if media_segments:
                meta_t["media_t_start_ms"] = media_segments[0]["t_start_ms"]
                meta_t["media_t_end_ms"] = media_segments[-1]["t_end_ms"]
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.stem,
                source_uri=str(path),
                mime_type="text/vtt" if suffix in {".vtt", ".srt"} else "application/json",
                content=clean_transcript,
                acl_groups=acls,
                metadata=meta_t,
            )

        # 5. JSONL / JSON array of records (zero-model structured table)
        if suffix in {".jsonl", ".json"}:
            parsed_rows = cls._try_parse_json_records(raw_text)
            if parsed_rows:
                headers = list(dict.fromkeys(k for r in parsed_rows for k in r.keys()))
                triples = cls._extract_triples_from_row_dicts(
                    parsed_rows,
                    table_title=path.stem,
                    sheet_name=path.name,
                    headers=headers,
                )
                preview = "\n".join(json.dumps(r, ensure_ascii=False) for r in parsed_rows[:50])
                return RawDocumentInput(
                    doc_id=doc_id,
                    kb_id=kb_id,
                    tenant_id=tenant_id,
                    domain_tag=domain_tag,
                    title=path.stem,
                    source_uri=str(path),
                    mime_type="application/json",
                    content=preview,
                    acl_groups=acls,
                    metadata={
                        "parser_engine": "zero_model_json_records",
                        "zero_model_parsed": True,
                        "sheet_name": path.name,
                        "structured_triples": triples,
                    },
                )

        # 5b. Zero-Model SQL DDL Schema Parsing (.sql)
        if suffix == ".sql":
            ddl_md, entities, triples = cls.parse_sql_ddl_to_triples(
                raw_text, catalog_name="sql_ddl", schema_name=path.stem
            )
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.name,
                source_uri=str(path),
                mime_type="application/sql",
                content=raw_text if len(raw_text) <= 4000 else ddl_md,
                acl_groups=acls,
                metadata={
                    "parser_engine": "zero_model_sql_ddl",
                    "zero_model_parsed": True,
                    "structured_entities": entities,
                    "structured_triples": triples,
                },
            )

        # 5c. HTML / HTM Document & Table Preprocessor (.html, .htm)
        if suffix in {".html", ".htm"}:
            html_md, html_triples = cls.parse_html_to_markdown_and_triples(
                raw_text, doc_title=path.stem
            )
            return RawDocumentInput(
                doc_id=doc_id,
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                title=path.stem,
                source_uri=str(path),
                mime_type="text/html",
                content=html_md,
                acl_groups=acls,
                metadata={
                    "parser_engine": "html_document_ingestor",
                    "structured_triples": html_triples,
                },
            )

        # 6. Markdown / Plaintext with automatic Markdown table-to-triple extraction
        triples = cls.extract_triples_from_markdown_tables(raw_text, table_title=path.stem)
        return RawDocumentInput(
            doc_id=doc_id,
            kb_id=kb_id,
            tenant_id=tenant_id,
            domain_tag=domain_tag,
            title=path.stem,
            source_uri=str(path),
            mime_type="text/markdown",
            content=raw_text,
            acl_groups=acls,
            metadata={"parser_engine": "markdown_table_ingestor", "structured_triples": triples},
        )

    @staticmethod
    def _export_docling_with_page_markers(doc_obj: Any, suffix: str = ".pdf") -> str:
        """Preserves page/slide numbers from IBM Docling items when available."""
        try:
            iterate = getattr(doc_obj, "iterate_items", None)
            if callable(iterate):
                parts: list[str] = []
                last_page: int | None = None
                for item_pair in iterate():
                    item = item_pair[0] if isinstance(item_pair, tuple) else item_pair
                    prov = getattr(item, "prov", None)
                    if isinstance(prov, list) and prov:
                        pno = getattr(prov[0], "page_no", None)
                        if isinstance(pno, int) and pno != last_page:
                            parts.append(f"<!-- page: {pno} -->")
                            last_page = pno
                    txt = getattr(item, "text", None)
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
                if parts:
                    return "\n\n".join(parts)
        except Exception:
            pass
        return str(doc_obj.export_to_markdown())

    @staticmethod
    def _try_parse_json_records(raw_text: str) -> list[dict[str, Any]]:
        stripped = raw_text.strip()
        if not stripped:
            return []
        try:
            if stripped.startswith("["):
                arr = json.loads(stripped)
                if isinstance(arr, list) and arr and all(isinstance(x, dict) for x in arr):
                    return arr
            rows: list[dict[str, Any]] = []
            for ln in stripped.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                obj = json.loads(ln_s)
                if not isinstance(obj, dict):
                    return []
                rows.append(obj)
            return rows
        except Exception:
            return []

    # -------------------------------------------------------------------------
    # Zero-Model Source Code AST & Structural Declaration Preprocessor
    # -------------------------------------------------------------------------

    @classmethod
    def parse_source_code_to_triples(
        cls,
        source_code: str,
        module_name: str,
        language_hint: str = "py",
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Deterministically extracts module, class, function, inheritance, call, and import triples
        from source code with exact line & character coordinates and zero AI model calls.
        """
        line_offsets = _line_offset_table(source_code)
        lines = source_code.splitlines()

        def _loc(line_start: int, line_end: int, symbol: str) -> dict[str, Any]:
            ls = max(1, min(line_start, max(len(lines), 1)))
            le = max(ls, min(line_end, max(len(lines), 1)))
            c0 = line_offsets[ls - 1] if (ls - 1) < len(line_offsets) else 0
            c1 = (
                (line_offsets[le] - 1)
                if le < len(line_offsets)
                else len(source_code)
            )
            return {
                "char_start": max(0, c0),
                "char_end": max(c0, c1),
                "line_start": ls,
                "line_end": le,
                "symbol_path": symbol,
            }

        entities: list[dict[str, Any]] = [
            {
                "name": module_name,
                "class_name": "CodeModule",
                "summary": f"Source module {module_name} ({language_hint})",
                "source_locator": _loc(1, max(1, len(lines)), module_name),
            }
        ]
        triples: list[dict[str, Any]] = []

        if language_hint == "py":
            tree = ast.parse(source_code)
            defined_funcs: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined_funcs.add(node.name)
                elif isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            defined_funcs.add(f"{node.name}.{item.name}")
                            defined_funcs.add(item.name)

            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        loc = _loc(node.lineno, getattr(node, "end_lineno", node.lineno), module_name)
                        quote = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
                        triples.append(
                            {
                                "subject": module_name,
                                "subject_class": "CodeModule",
                                "predicate": "IMPORTS_MODULE",
                                "object": alias.name,
                                "object_class": "CodeModule",
                                "confidence": 1.0,
                                "evidence_quote": quote,
                                "source_locator": loc,
                            }
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    loc = _loc(node.lineno, getattr(node, "end_lineno", node.lineno), module_name)
                    quote = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "IMPORTS_MODULE",
                            "object": node.module,
                            "object_class": "CodeModule",
                            "confidence": 1.0,
                            "evidence_quote": quote,
                            "source_locator": loc,
                        }
                    )
                elif isinstance(node, ast.ClassDef):
                    sym = f"{module_name}:{node.name}"
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    loc = _loc(node.lineno, end_ln, sym)
                    quote = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
                    entities.append(
                        {
                            "name": node.name,
                            "class_name": "CodeClass",
                            "summary": (ast.get_docstring(node) or f"Class {node.name} in {module_name}")[:200],
                            "source_locator": loc,
                        }
                    )
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "DEFINES_CLASS",
                            "object": node.name,
                            "object_class": "CodeClass",
                            "confidence": 1.0,
                            "evidence_quote": quote,
                            "source_locator": loc,
                        }
                    )
                    for base in node.bases:
                        base_name = ast.unparse(base).strip() if hasattr(ast, "unparse") else ""
                        if base_name and base_name not in {"object", "ABC"}:
                            triples.append(
                                {
                                    "subject": node.name,
                                    "subject_class": "CodeClass",
                                    "predicate": "INHERITS_FROM",
                                    "object": base_name.split("[")[0],
                                    "object_class": "CodeClass",
                                    "confidence": 1.0,
                                    "evidence_quote": quote,
                                    "source_locator": loc,
                                }
                            )
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            m_name = f"{node.name}.{item.name}"
                            m_sym = f"{module_name}:{m_name}"
                            m_end = getattr(item, "end_lineno", item.lineno)
                            m_loc = _loc(item.lineno, m_end, m_sym)
                            m_quote = lines[item.lineno - 1].strip() if item.lineno <= len(lines) else ""
                            entities.append(
                                {
                                    "name": m_name,
                                    "class_name": "CodeFunction",
                                    "summary": (ast.get_docstring(item) or f"Method {m_name}")[:200],
                                    "source_locator": m_loc,
                                }
                            )
                            triples.append(
                                {
                                    "subject": node.name,
                                    "subject_class": "CodeClass",
                                    "predicate": "DEFINES_METHOD",
                                    "object": m_name,
                                    "object_class": "CodeFunction",
                                    "confidence": 1.0,
                                    "evidence_quote": m_quote,
                                    "source_locator": m_loc,
                                }
                            )
                            cls._extract_ast_calls(
                                item, m_name, module_name, node.name, defined_funcs, lines, _loc, triples
                            )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f_sym = f"{module_name}:{node.name}"
                    f_end = getattr(node, "end_lineno", node.lineno)
                    f_loc = _loc(node.lineno, f_end, f_sym)
                    f_quote = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
                    entities.append(
                        {
                            "name": node.name,
                            "class_name": "CodeFunction",
                            "summary": (ast.get_docstring(node) or f"Function {node.name} in {module_name}")[:200],
                            "source_locator": f_loc,
                        }
                    )
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "DEFINES_FUNCTION",
                            "object": node.name,
                            "object_class": "CodeFunction",
                            "confidence": 1.0,
                            "evidence_quote": f_quote,
                            "source_locator": f_loc,
                        }
                    )
                    cls._extract_ast_calls(
                        node, node.name, module_name, None, defined_funcs, lines, _loc, triples
                    )
        else:
            # Structural zero-model pass for TypeScript / JavaScript / Go / Java / Rust
            for idx, ln in enumerate(lines, start=1):
                s = ln.strip()
                m_imp = re.match(r"^import\s+.*?\bfrom\s+['\"]([^'\"]+)['\"]", s)
                if m_imp:
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "IMPORTS_MODULE",
                            "object": m_imp.group(1),
                            "object_class": "CodeModule",
                            "confidence": 1.0,
                            "evidence_quote": s,
                            "source_locator": _loc(idx, idx, module_name),
                        }
                    )
                    continue
                m_cls = re.match(
                    r"^(?:export\s+)?(?:abstract\s+)?(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+extends\s+([A-Za-z_][A-Za-z0-9_]*))?",
                    s,
                )
                if m_cls:
                    cname, bname = m_cls.group(1), m_cls.group(2)
                    loc = _loc(idx, idx, f"{module_name}:{cname}")
                    entities.append({"name": cname, "class_name": "CodeClass", "source_locator": loc})
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "DEFINES_CLASS",
                            "object": cname,
                            "object_class": "CodeClass",
                            "confidence": 1.0,
                            "evidence_quote": s,
                            "source_locator": loc,
                        }
                    )
                    if bname:
                        triples.append(
                            {
                                "subject": cname,
                                "subject_class": "CodeClass",
                                "predicate": "INHERITS_FROM",
                                "object": bname,
                                "object_class": "CodeClass",
                                "confidence": 1.0,
                                "evidence_quote": s,
                                "source_locator": loc,
                            }
                        )
                    continue
                m_fn = re.match(
                    r"^(?:export\s+)?(?:async\s+)?(?:function|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                    s,
                )
                if m_fn:
                    fname = m_fn.group(1)
                    loc = _loc(idx, idx, f"{module_name}:{fname}")
                    entities.append({"name": fname, "class_name": "CodeFunction", "source_locator": loc})
                    triples.append(
                        {
                            "subject": module_name,
                            "subject_class": "CodeModule",
                            "predicate": "DEFINES_FUNCTION",
                            "object": fname,
                            "object_class": "CodeFunction",
                            "confidence": 1.0,
                            "evidence_quote": s,
                            "source_locator": loc,
                        }
                    )

        summary_lines = [f"# Source Module `{module_name}` ({language_hint})"]
        for t in triples[:80]:
            summary_lines.append(f"- `{t['subject']}` --{t['predicate']}--> `{t['object']}`")
        return "\n".join(summary_lines), entities, triples

    # -------------------------------------------------------------------------
    # Zero-Model SQL DDL & HTML Table Preprocessors
    # -------------------------------------------------------------------------

    @classmethod
    def parse_sql_ddl_to_triples(
        cls,
        raw_sql: str,
        *,
        catalog_name: str = "sql_ddl",
        schema_name: str = "public",
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Deterministically parses `.sql` `CREATE TABLE` DDL into `DataTable`, `DataColumn`, and
        relational domain ontology classes/triples with exact line and character `SourceLocator`s
        and zero LLM calls.
        """
        from .adapters.warehouse_adapters import ddl_to_unity_catalog_tables
        from .catalog_ingestor import CatalogIngestionRequest, DataPlatformCatalogIngestor
        from .models import EnterpriseCompiledTBox
        from .schema_ontology_inducer import (
            RelationalSchemaOntologyInducer,
            SchemaOntologyInductionRequest,
        )

        line_offsets = _line_offset_table(raw_sql)
        lines = raw_sql.splitlines()

        def _find_table_locator(table_name: str) -> dict[str, Any]:
            pat = re.compile(
                rf"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?(?:[A-Za-z0-9_]+\.)*{re.escape(table_name)}[\"`\]]?\b.*?;",
                re.I | re.S,
            )
            m = pat.search(raw_sql)
            if not m:
                return {
                    "char_start": 0,
                    "char_end": min(len(raw_sql), 120),
                    "line_start": 1,
                    "line_end": max(1, min(len(lines), 5)),
                    "symbol_path": f"{schema_name}.{table_name}",
                }
            c0, c1 = m.start(), m.end()
            ls = 1 + sum(1 for off in line_offsets[1:] if off <= c0)
            le = 1 + sum(1 for off in line_offsets[1:] if off < c1)
            return {
                "char_start": c0,
                "char_end": c1,
                "line_start": ls,
                "line_end": max(ls, le),
                "symbol_path": f"{schema_name}.{table_name}",
            }

        clean_schema = re.sub(r"[^A-Za-z0-9_]+", "_", schema_name).strip("_") or "public"
        uc_payload = ddl_to_unity_catalog_tables(
            raw_sql,
            catalog_name=catalog_name,
            schema_name=clean_schema,
        )
        specs = DataPlatformCatalogIngestor.from_databricks_unity_catalog_payload(uc_payload)
        if not specs:
            return raw_sql, [], []

        cat_docs, _ = DataPlatformCatalogIngestor.compile_catalog_to_raw_documents(
            CatalogIngestionRequest(
                tenant_id="sql_ddl",
                kb_id="kb_sql_ddl",
                platform="postgres",
                tables=specs,
                column_graph_mode="key_and_tagged",
                auto_build_graph=False,
            )
        )
        _classes, _rels, onto_docs, _res = RelationalSchemaOntologyInducer.induce_from_schema(
            SchemaOntologyInductionRequest(
                tenant_id="sql_ddl",
                kb_id="kb_sql_ddl",
                platform="postgres",
                tables=specs,
                auto_build_graph=False,
            ),
            existing_tbox=EnterpriseCompiledTBox(tenant_id="sql_ddl"),
        )

        loc_by_fqn = {s.fqn: _find_table_locator(s.table_name) for s in specs}
        entities: list[dict[str, Any]] = []
        triples: list[dict[str, Any]] = []
        summary_parts: list[str] = [f"# SQL DDL Schema `{catalog_name}.{clean_schema}`"]

        for doc in [*cat_docs, *onto_docs]:
            t_fqn = str(doc.metadata.get("table_fqn") or "")
            loc = loc_by_fqn.get(t_fqn)
            c0 = int(loc["char_start"]) if loc else 0
            c1 = int(loc["char_end"]) if loc else min(len(raw_sql), 120)
            quote = raw_sql[c0:c1].strip()[:260] if raw_sql else doc.title
            for se in doc.metadata.get("structured_entities", []):
                if isinstance(se, dict):
                    entities.append({**se, **({"source_locator": loc} if loc else {})})
            for st in doc.metadata.get("structured_triples", []):
                if isinstance(st, dict):
                    triples.append(
                        {
                            **st,
                            "evidence_quote": quote,
                            **({"source_locator": loc} if loc else {}),
                        }
                    )
            summary_parts.append(doc.content)

        return "\n\n".join(summary_parts), entities, triples

    @classmethod
    def parse_html_to_markdown_and_triples(
        cls,
        raw_html: str,
        doc_title: str = "html_document",
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Converts HTML headings, paragraphs, list items, and `<table>` elements into clean
        Markdown + cell-located (`R{row}C{col}`) structured triples using stdlib `html.parser`.
        """

        class _SimpleHTMLTableAndTextParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.skip_depth = 0
                self.in_table = False
                self.in_row = False
                self.in_cell = False
                self.heading_level = 0
                self.buf: list[str] = []
                self.blocks: list[str] = []
                self.tables: list[list[list[str]]] = []
                self.cur_table: list[list[str]] = []
                self.cur_row: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                t = tag.lower()
                if t in {"script", "style", "noscript"}:
                    self.skip_depth += 1
                    return
                if self.skip_depth:
                    return
                if t in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    self._flush_text_block()
                    self.heading_level = int(t[1])
                elif t in {"p", "li", "div", "section", "article"} and not self.in_table:
                    self._flush_text_block()
                elif t == "table":
                    self._flush_text_block()
                    self.in_table = True
                    self.cur_table = []
                elif t == "tr" and self.in_table:
                    self.in_row = True
                    self.cur_row = []
                elif t in {"th", "td"} and self.in_row:
                    self.in_cell = True
                    self.buf = []

            def handle_endtag(self, tag: str) -> None:
                t = tag.lower()
                if t in {"script", "style", "noscript"} and self.skip_depth > 0:
                    self.skip_depth -= 1
                    return
                if self.skip_depth:
                    return
                if t in {"th", "td"} and self.in_cell:
                    self.cur_row.append(" ".join("".join(self.buf).split()))
                    self.buf = []
                    self.in_cell = False
                elif t == "tr" and self.in_row:
                    if any(c for c in self.cur_row):
                        self.cur_table.append(self.cur_row)
                    self.cur_row = []
                    self.in_row = False
                elif t == "table" and self.in_table:
                    if self.cur_table:
                        self.tables.append(self.cur_table)
                    self.cur_table = []
                    self.in_table = False
                elif t in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    txt = " ".join("".join(self.buf).split())
                    if txt:
                        self.blocks.append(f"{'#' * max(1, self.heading_level)} {txt}")
                    self.buf = []
                    self.heading_level = 0
                elif t in {"p", "li"} and not self.in_table:
                    self._flush_text_block(prefix="- " if t == "li" else "")

            def handle_data(self, data: str) -> None:
                if self.skip_depth:
                    return
                if self.in_cell or not self.in_table:
                    self.buf.append(data)

            def _flush_text_block(self, prefix: str = "") -> None:
                if self.in_table:
                    return
                txt = " ".join("".join(self.buf).split())
                self.buf = []
                if txt:
                    self.blocks.append(f"{prefix}{txt}")

        parser = _SimpleHTMLTableAndTextParser()
        parser.feed(raw_html)
        parser._flush_text_block()

        all_triples: list[dict[str, Any]] = []
        md_parts = list(parser.blocks)
        for tbl_idx, grid in enumerate(parser.tables, start=1):
            if len(grid) < 2:
                continue
            headers = [h or f"col_{i + 1}" for i, h in enumerate(grid[0])]
            md_tbl = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
            ]
            row_dicts: list[dict[str, str]] = []
            for r in grid[1:]:
                padded = [*r, *([""] * max(0, len(headers) - len(r)))][: len(headers)]
                md_tbl.append("| " + " | ".join(padded) + " |")
                row_dicts.append(dict(zip(headers, padded)))
            md_parts.append("\n".join(md_tbl))
            all_triples.extend(
                cls._extract_triples_from_row_dicts(
                    row_dicts,
                    table_title=doc_title,
                    sheet_name=f"{doc_title}#table{tbl_idx}",
                    headers=headers,
                )
            )

        return ("\n\n".join(md_parts) if md_parts else raw_html), all_triples

    @staticmethod
    def _extract_ast_calls(
        fn_node: ast.AST,
        caller_name: str,
        module_name: str,
        enclosing_class: str | None,
        defined_funcs: set[str],
        lines: list[str],
        loc_fn: Any,
        triples: list[dict[str, Any]],
    ) -> None:
        seen_callees: set[str] = set()
        for sub in ast.walk(fn_node):
            if not isinstance(sub, ast.Call):
                continue
            callee = ""
            if isinstance(sub.func, ast.Name) and sub.func.id in defined_funcs:
                callee = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                if (
                    enclosing_class
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "self"
                    and f"{enclosing_class}.{sub.func.attr}" in defined_funcs
                ):
                    callee = f"{enclosing_class}.{sub.func.attr}"
                elif sub.func.attr in defined_funcs:
                    callee = sub.func.attr
            if callee and callee != caller_name and callee not in seen_callees:
                seen_callees.add(callee)
                ln_no = getattr(sub, "lineno", 1)
                quote = lines[ln_no - 1].strip() if 1 <= ln_no <= len(lines) else ""
                triples.append(
                    {
                        "subject": caller_name,
                        "subject_class": "CodeFunction",
                        "predicate": "CALLS_FUNCTION",
                        "object": callee,
                        "object_class": "CodeFunction",
                        "confidence": 1.0,
                        "evidence_quote": quote,
                        "source_locator": loc_fn(ln_no, ln_no, f"{module_name}:{caller_name}"),
                    }
                )

    # -------------------------------------------------------------------------
    # Time-Coded Audio / Video Transcript Preprocessor (.vtt, .srt, Whisper JSON)
    # -------------------------------------------------------------------------

    @classmethod
    def parse_media_transcript(
        cls,
        raw_text: str,
        fmt: str = "vtt",
        doc_title: str = "recording",
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Parses WebVTT, SubRip (.srt), or Whisper segment JSON into clean narrative text +
        `media_segments` (`t_start_ms`, `t_end_ms`, `char_start`, `char_end`) + speaker triples.
        """
        segments: list[dict[str, Any]] = []
        speaker_triples: list[dict[str, Any]] = []
        text_parts: list[str] = []
        cursor = 0

        if fmt == "json":
            data = json.loads(raw_text)
            for seg in data.get("segments", []):
                txt = str(seg.get("text") or "").strip()
                if not txt:
                    continue
                t0 = int(round(float(seg.get("start", 0.0)) * 1000))
                t1 = int(round(float(seg.get("end", 0.0)) * 1000))
                spk = str(seg.get("speaker") or "").strip()
                line_out = f"[{spk}] {txt}" if spk else txt
                c0 = cursor
                c1 = c0 + len(line_out)
                segments.append({"t_start_ms": t0, "t_end_ms": t1, "char_start": c0, "char_end": c1})
                if spk:
                    speaker_triples.append(
                        {
                            "subject": spk,
                            "subject_class": "Person",
                            "predicate": "PARTICIPATED_IN_RECORDING",
                            "object": doc_title,
                            "object_class": "MediaRecording",
                            "confidence": 1.0,
                            "evidence_quote": line_out,
                            "source_locator": {
                                "char_start": c0,
                                "char_end": c1,
                                "media_t_start_ms": t0,
                                "media_t_end_ms": t1,
                            },
                        }
                    )
                text_parts.append(line_out)
                cursor = c1 + 2
            return "\n\n".join(text_parts), segments, speaker_triples

        blocks = re.split(r"\r?\n\s*\r?\n", raw_text.strip())
        for blk in blocks:
            b_lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not b_lines or b_lines[0].upper().startswith("WEBVTT"):
                continue
            ts_match = None
            ts_idx = -1
            for idx, ln in enumerate(b_lines):
                m = _VTT_TS_RE.search(ln)
                if m:
                    ts_match = m
                    ts_idx = idx
                    break
            if ts_match is None:
                continue
            t0 = _ts_to_ms(ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4))
            t1 = _ts_to_ms(ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8))
            utterance = " ".join(b_lines[ts_idx + 1 :]).strip()
            if not utterance:
                continue
            spk = ""
            m_v = re.match(r"^<v\s+([^>]+)>(.*)$", utterance)
            m_b = re.match(r"^\[([A-Za-z0-9_\-\s]{2,40})\]:?\s*(.*)$", utterance)
            if m_v:
                spk, utterance = m_v.group(1).strip(), m_v.group(2).replace("</v>", "").strip()
            elif m_b:
                spk, utterance = m_b.group(1).strip(), m_b.group(2).strip()
            line_out = f"[{spk}] {utterance}" if spk else utterance
            c0 = cursor
            c1 = c0 + len(line_out)
            segments.append({"t_start_ms": t0, "t_end_ms": t1, "char_start": c0, "char_end": c1})
            if spk:
                speaker_triples.append(
                    {
                        "subject": spk,
                        "subject_class": "Person",
                        "predicate": "PARTICIPATED_IN_RECORDING",
                        "object": doc_title,
                        "object_class": "MediaRecording",
                        "confidence": 1.0,
                        "evidence_quote": line_out,
                        "source_locator": {
                            "char_start": c0,
                            "char_end": c1,
                            "media_t_start_ms": t0,
                            "media_t_end_ms": t1,
                        },
                    }
                )
            text_parts.append(line_out)
            cursor = c1 + 2

        return "\n\n".join(text_parts), segments, speaker_triples

    # -------------------------------------------------------------------------
    # Zero-Model Tabular Preprocessor (CSV / TSV / Markdown Tables + Cell Refs)
    # -------------------------------------------------------------------------

    @classmethod
    def parse_csv_to_markdown_and_triples(
        cls,
        csv_content: str,
        delimiter: str = ",",
        table_title: str = "TabularRecord",
        sheet_name: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        reader = csv.DictReader(io.StringIO(csv_content.strip()), delimiter=delimiter)
        rows = list(reader)
        if not rows or not reader.fieldnames:
            return csv_content, []

        headers = [h.strip() for h in reader.fieldnames if h is not None]
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in rows:
            md_lines.append("| " + " | ".join(str(row.get(h, "")).strip() for h in headers) + " |")
        md_text = "\n".join(md_lines)
        triples = cls._extract_triples_from_row_dicts(
            rows,
            table_title=table_title,
            sheet_name=sheet_name,
            headers=headers,
        )
        return md_text, triples

    @classmethod
    def extract_triples_from_markdown_tables(
        cls, markdown_text: str, table_title: str = "TabularRecord"
    ) -> list[dict[str, Any]]:
        """Parses GitHub-flavored Markdown tables into structured KG triples with row/cell locators."""
        lines = [ln.strip() for ln in markdown_text.splitlines()]
        all_triples: list[dict[str, Any]] = []
        i = 0
        while i + 2 < len(lines):
            if lines[i].startswith("|") and re.match(r"^\|[\s\-\:\|]+\|$", lines[i + 1]):
                headers = [c.strip() for c in lines[i].strip("|").split("|")]
                row_dicts: list[dict[str, str]] = []
                j = i + 2
                while j < len(lines) and lines[j].startswith("|"):
                    vals = [c.strip() for c in lines[j].strip("|").split("|")]
                    if len(vals) == len(headers):
                        row_dicts.append(dict(zip(headers, vals)))
                    j += 1
                all_triples.extend(
                    cls._extract_triples_from_row_dicts(
                        row_dicts,
                        table_title=table_title,
                        headers=headers,
                        start_line_1based=i + 3,
                    )
                )
                i = j
            else:
                i += 1
        return all_triples

    @staticmethod
    def _extract_triples_from_row_dicts(
        rows: list[dict[str, Any]],
        table_title: str = "TabularRecord",
        sheet_name: str = "",
        headers: list[str] | None = None,
        start_line_1based: int = 2,
    ) -> list[dict[str, Any]]:
        """
        Zero-model deterministic row-to-triple compiler:
          1. Preserves exact enterprise SRE/FinOps column mappings (`DEPENDS_ON`, `DEPLOYED_IN_PRIMARY`,
             `OWNED_BY_PRIMARY`, `GOVERNED_BY`, `MAINTAINED_BY_TEAM`, `AFFECTS_ASSET`).
          2. Generalizes to arbitrary domain tables by identifying the primary entity column (`service`,
             `name`, `title`, `id`, `*_id`, `*_name`, or column 0) and emitting schema-safe triples
             with exact `row_index` and `cell_ref` (`R{row}C{col}`) coordinates.
        """
        if not rows:
            return []
        triples: list[dict[str, Any]] = []
        col_predicate_map: list[tuple[set[str], str, str]] = [
            ({"database", "datastore", "depends_on", "upstream_db", "db_cluster"}, "DEPENDS_ON", "DatabaseCluster"),
            ({"region", "primary_region", "cloud_region"}, "DEPLOYED_IN_PRIMARY", "CloudRegion"),
            ({"cost_center", "costcenter", "budget_unit"}, "OWNED_BY_PRIMARY", "CostCenter"),
            ({"compliance", "standard", "regulation", "governed_by"}, "GOVERNED_BY", "ComplianceStandard"),
            ({"team", "owner_team", "squad", "maintained_by"}, "MAINTAINED_BY_TEAM", "EngineeringTeam"),
            ({"cve", "vulnerability"}, "AFFECTS_ASSET", "SecurityVulnerability"),
        ]
        known_sre_aliases = set().union(*(s for s, _, _ in col_predicate_map))
        sre_subject_keys = ("service", "microservice", "system", "asset", "entity")

        raw_headers = headers or list(rows[0].keys())
        norm_to_col_idx = {
            h.strip().lower().replace(" ", "_"): idx + 1 for idx, h in enumerate(raw_headers)
        }
        default_subj_cls = normalize_ontology_class_name(table_title) if table_title else "TabularRecord"
        if default_subj_cls.endswith("s") and len(default_subj_cls) > 4 and not default_subj_cls.endswith("ss"):
            default_subj_cls = default_subj_cls[:-1]

        for r_offset, row in enumerate(rows):
            row_num = r_offset + 2  # Row 1 = header, Row 2..N = data rows
            line_no = start_line_1based + r_offset
            norm_row = {
                str(k).strip().lower().replace(" ", "_"): str(v).strip()
                for k, v in row.items()
                if k is not None and v is not None and str(v).strip()
            }
            if not norm_row:
                continue

            sre_subject = next((norm_row[k] for k in sre_subject_keys if norm_row.get(k)), "")
            subj_key = next((k for k in sre_subject_keys if norm_row.get(k)), "")
            subj_cls = "CloudService" if sre_subject else default_subj_cls

            if not sre_subject:
                # General primary-key / entity-name column discovery
                for cand_k in norm_row:
                    if cand_k in {"name", "title", "id", "code", "entity_name"} or cand_k.endswith(
                        ("_name", "_id", "_code")
                    ):
                        subj_key = cand_k
                        break
                if not subj_key:
                    subj_key = next(iter(norm_row.keys()))
            subject = sre_subject or norm_row.get(subj_key, "")
            if not subject or subject.lower() in {"none", "n/a", "-", "null"}:
                continue

            row_quote = " | ".join(f"{k}={v}" for k, v in list(norm_row.items())[:8])

            # Pass A: Known SRE/FinOps column mappings
            matched_cols: set[str] = {subj_key}
            if sre_subject:
                for col_aliases, predicate, obj_cls in col_predicate_map:
                    for alias in col_aliases:
                        val = norm_row.get(alias)
                        if val and val.lower() not in {"none", "n/a", "-"}:
                            matched_cols.add(alias)
                            c_idx = norm_to_col_idx.get(alias, 2)
                            loc = {
                                "line_start": line_no,
                                "line_end": line_no,
                                "row_index": row_num,
                                "cell_ref": f"R{row_num}C{c_idx}",
                                **({"sheet_name": sheet_name} if sheet_name else {}),
                            }
                            if predicate == "AFFECTS_ASSET":
                                triples.append(
                                    {
                                        "subject": val,
                                        "subject_class": obj_cls,
                                        "predicate": predicate,
                                        "object": subject,
                                        "object_class": "CloudService",
                                        "confidence": 0.96,
                                        "evidence_quote": row_quote,
                                        "source_locator": loc,
                                    }
                                )
                            else:
                                triples.append(
                                    {
                                        "subject": subject,
                                        "subject_class": "CloudService",
                                        "predicate": predicate,
                                        "object": val,
                                        "object_class": obj_cls,
                                        "confidence": 0.96,
                                        "evidence_quote": row_quote,
                                        "source_locator": loc,
                                    }
                                )

            # Pass B: General header-driven columns (skip pure free-text notes > 100 chars or numeric metrics)
            for col_k, val in norm_row.items():
                if col_k in matched_cols or col_k in known_sre_aliases:
                    continue
                if val.lower() in {"none", "n/a", "-", "null", "true", "false"} or len(val) > 100:
                    continue
                if re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", val):
                    continue
                c_idx = norm_to_col_idx.get(col_k, 2)
                loc = {
                    "line_start": line_no,
                    "line_end": line_no,
                    "row_index": row_num,
                    "cell_ref": f"R{row_num}C{c_idx}",
                    **({"sheet_name": sheet_name} if sheet_name else {}),
                }
                if col_k.endswith("_id") and len(col_k) > 3:
                    stem = col_k[:-3]
                    pred = normalize_ontology_predicate(f"REFERENCES_{stem}")
                    obj_cls = normalize_ontology_class_name(stem)
                else:
                    pred = normalize_ontology_predicate(f"HAS_{col_k}")
                    obj_cls = normalize_ontology_class_name(col_k)
                triples.append(
                    {
                        "subject": subject,
                        "subject_class": subj_cls,
                        "predicate": pred,
                        "object": val,
                        "object_class": obj_cls,
                        "confidence": 0.95,
                        "evidence_quote": row_quote,
                        "source_locator": loc,
                    }
                )
        return triples
