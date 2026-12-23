"""
Concepts of an imported OKF bundle as `ConceptRecord`s, so that `search_concepts`, `get_concept` and
`get_context` serve them like the concepts this service writes itself. The file is the source: its
status, reviews and expiry date are taken over, and every paragraph cites the file. No model is used.
"""
from __future__ import annotations

import re
from typing import Any

from .concept_models import ConceptClaim, ConceptRecord, ConceptSection, ConceptSource, VerificationEvent, table_mentions
from .page_scorer import PageKind

ORIGIN_PREFIX = "okf:"
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+")
_KINDS = (
    (PageKind.METRIC, ("metric", "kpi", "measure")),
    (PageKind.POLICY, ("policy", "rule", "standard", "guideline", "control")),
    (PageKind.RUNBOOK, ("runbook", "playbook", "procedure", "howto")),
    (PageKind.DECISION, ("decision", "adr")),
    (PageKind.SYSTEM, ("system", "service", "application", "microservice", "platform")),
    (PageKind.DEFINITION, ("definition", "glossary", "term", "concept")),
)


def kind_of_type(okf_type: str) -> PageKind:
    words = set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", okf_type).lower()))
    return next((k for k, names in _KINDS if words & set(names)), PageKind.OTHER)


def _as_list(value: Any) -> list[Any]:
    """OKF v0.3 11.2: null and empty are absent, a single item is a list of one."""
    if value is None or value == "" or value == [] or value == {}:
        return []
    return value if isinstance(value, list) else [value]


def _sections(body: str, source_id: str) -> list[ConceptSection]:
    out: list[ConceptSection] = []
    heading, lines = "Definition", []  # type: str, list[str]

    def flush() -> None:
        texts, ordered, para = [], False, []  # type: list[str], bool, list[str]
        for line in [*lines, ""]:
            item = _ORDERED_RE.match(line) or _BULLET_RE.match(line)
            if item or not line.strip():
                if para:
                    texts.append(" ".join(para))
                para = []
            if item:
                ordered = ordered or bool(_ORDERED_RE.match(line))
                line = line[item.end():]
            if line.strip():
                para.append(line.strip())
        claims = [ConceptClaim(text=t, source_id=source_id, quote=t) for t in texts]
        if claims:
            out.append(ConceptSection(heading=heading, claims=claims, ordered=ordered))

    for line in _FENCE_RE.sub("", body).splitlines():
        if re.match(r"^#{1,6}\s+\S", line):
            flush()
            heading, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    flush()
    return out


def concept_id_for(bundle_id: str, concept_key: str) -> str:
    return f"okf/{bundle_id}/{concept_key}"


def concept_from_okf(
    *,
    bundle_id: str,
    concept_key: str,
    frontmatter: dict[str, Any],
    body: str,
    title: str,
    domain_path: str,
    acl_groups: list[str],
    status: str,
    superseded_by_key: str | None,
    tenant_id: str,
    kb_id: str,
    doc_id: str,
    source_uri: str,
) -> ConceptRecord | None:
    """`None` for a file that says nothing beyond its title."""
    description = str(frontmatter.get("description") or "").strip()
    source = ConceptSource(source_id="src_1", kb_id=kb_id, page_id=doc_id, url=source_uri, title=title, acl_groups=list(acl_groups))
    sections = _sections(body, source.source_id)
    if description and not sections:
        sections = [ConceptSection(heading="Definition", claims=[ConceptClaim(text=description, source_id="src_1", quote=description)])]
    if not sections:
        return None
    generated = frontmatter.get("generated")
    verified = [
        VerificationEvent(by=str(v["by"]).strip(), at=str(v["at"]).strip())
        for v in _as_list(frontmatter.get("verified"))
        if isinstance(v, dict) and v.get("by") and v.get("at")
    ]
    if isinstance(generated, dict) and generated.get("by"):
        verified = [v for v in verified if v.by != str(generated["by"]).strip()]  # no reviewing one's own work
    stale_after = frontmatter.get("stale_after")
    record = ConceptRecord(
        concept_id=concept_id_for(bundle_id, concept_key),
        tenant_id=tenant_id,
        domain_path=domain_path,
        kind=kind_of_type(str(frontmatter.get("type") or "")),
        title=title,
        aliases=[str(a).strip() for a in _as_list(frontmatter.get("aliases")) if str(a).strip()],
        description=description or sections[0].claims[0].text,
        sections=sections,
        sources=[source],
        acl_groups=list(acl_groups),
        status=status,  # type: ignore[arg-type]
        generated_by=str(generated.get("by") or "") if isinstance(generated, dict) else "",
        # Without `generated`, every review is current
        generated_at=str(generated.get("at") or "") if isinstance(generated, dict) else "",
        verified=verified,
        stale_after=str(stale_after) if stale_after not in (None, "") else None,
        superseded_by=concept_id_for(bundle_id, superseded_by_key) if superseded_by_key else None,
        data_refs=table_mentions(f"{frontmatter.get('resource') or ''} {body}"),
        origin=f"{ORIGIN_PREFIX}{bundle_id}",
    )
    return record
