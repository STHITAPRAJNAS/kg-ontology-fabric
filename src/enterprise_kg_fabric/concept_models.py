"""
OKF Concept, Claim, Section, Source, Group, and Conflict models (Milestone 5 / Task 13).
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from .models import (
    ConceptConflict,
    SourceLocator,
    compute_sha256,
    normalize_domain_path,
    utc_now_iso,
)
from .page_scorer import PageKind

__all__ = [
    "ConceptClaim",
    "ConceptConflict",
    "ConceptGroup",
    "ConceptRecord",
    "ConceptSection",
    "ConceptSource",
    "VerificationEvent",
    "build_concept_id",
    "slugify_concept_title",
]

_TRAILING_KIND_WORDS_RE = re.compile(
    r"[\s\-_:]+(?:definition|metric|kpi|policy|standard|runbook|playbook|guide|overview|spec|specification)$",
    re.IGNORECASE,
)


_LEADING_KIND_WORDS_RE = re.compile(
    r"^(?:glossary|definition|metric|kpi|policy|standard|runbook|playbook|guide)\s*[:\u2013\u2014-]\s+",
    re.IGNORECASE,
)


def slugify_concept_title(title: str) -> str:
    """
    Produces a stable kebab-case concept slug from a page title so `concept_id` stays fixed
    even when body wording or subtitle suffixes change.
    """
    raw = str(title or "").strip()
    stripped = _LEADING_KIND_WORDS_RE.sub("", _TRAILING_KIND_WORDS_RE.sub("", raw).strip()).strip()
    base = stripped if len(re.sub(r"[^a-zA-Z0-9]+", "", stripped)) >= 3 else raw
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    return slug or "concept"


def build_concept_id(
    domain_path: str,
    kind: PageKind | str,
    title_or_slug: str,
    *,
    acl_disambiguator: str = "",
) -> str:
    """Builds `<domain_path>/<kind_lower>/<slug>` (with optional ACL split suffix when needed)."""
    dom = normalize_domain_path(domain_path or "") or "general"
    kind_str = (
        kind.value.lower() if isinstance(kind, PageKind) else str(kind or "other").strip().lower()
    )
    slug = slugify_concept_title(title_or_slug)
    if acl_disambiguator:
        slug = f"{slug}-{acl_disambiguator}"
    return f"{dom}/{kind_str}/{slug}"


class ConceptSource(BaseModel):
    source_id: str
    kb_id: str
    page_id: str
    url: str = ""
    title: str = ""
    version: str = ""
    content_sha256: str = ""
    last_modified: str | None = None
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class ConceptClaim(BaseModel):
    text: str
    source_id: str
    quote: str
    locator: SourceLocator | None = None


class ConceptSection(BaseModel):
    heading: str
    claims: list[ConceptClaim] = Field(default_factory=list)
    ordered: bool = False


class VerificationEvent(BaseModel):
    by: str
    at: str


_TABLE_NAME_RE = re.compile(r"(?<![\w.@/:-])[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*){1,3}(?![\w@/-]|\.\w)", re.IGNORECASE)


def table_mentions(text: str, limit: int = 50) -> list[str]:
    """Dotted names in `text` that could be tables, in lower case. Whether they are is checked later."""
    names = sorted({m.group(0).lower() for m in _TABLE_NAME_RE.finditer(text)} - {"e.g", "i.e"})
    return names[:limit]


class ConceptRecord(BaseModel):
    concept_id: str
    tenant_id: str = "enterprise_default"
    domain_path: str
    kind: PageKind
    title: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    sections: list[ConceptSection] = Field(default_factory=list)
    sources: list[ConceptSource] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    status: Literal["draft", "stable", "deprecated"] = "draft"
    generated_by: str = ""
    generated_at: str = Field(default_factory=utc_now_iso)
    verified: list[VerificationEvent] = Field(default_factory=list)
    stale_after: str | None = None
    superseded_by: str | None = None
    conflict_ids: list[str] = Field(default_factory=list)
    variant_concept_ids: list[str] = Field(default_factory=list)
    draft_reason: str = ""
    # Names of tables that the source pages mention, such as "gold.refunds". An export turns a name into
    # a pointer only when it fits exactly one table the caller may see.
    data_refs: list[str] = Field(default_factory=list)
    # "okf:<bundle>" for a concept that a team wrote in its own bundle. Builds do not rewrite it.
    origin: str = ""
    content_sha256: str = ""

    def model_post_init(self, __context: object) -> None:
        self.domain_path = normalize_domain_path(self.domain_path or "") or "general"
        if not self.content_sha256:
            self.content_sha256 = self.compute_meaning_sha256()

    def compute_meaning_sha256(self) -> str:
        """Normalized hash over meaning-bearing title, description, and section claim texts."""
        norm_parts = [
            " ".join(self.title.lower().split()),
            " ".join(self.description.lower().split()),
        ]
        for sec in self.sections:
            norm_parts.append(f"## {' '.join(sec.heading.lower().split())}|ordered={sec.ordered}")
            claim_texts = [" ".join(c.text.lower().split()) for c in sec.claims]
            norm_parts.extend(claim_texts if sec.ordered else sorted(claim_texts))
        return compute_sha256("\n".join(norm_parts))


class ConceptGroup(BaseModel):
    concept_id: str = ""
    domain_path: str
    kind: PageKind
    title: str
    aliases: list[str] = Field(default_factory=list)
    page_ids: list[str] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    conflicts: list[str] = Field(default_factory=list)
    variant_concept_ids: list[str] = Field(default_factory=list)
    has_order_reliable_page: bool = True
    max_demand: float = 0.0
    has_named_owner: bool = False

    def model_post_init(self, __context: object) -> None:
        self.domain_path = normalize_domain_path(self.domain_path or "") or "general"
        if not self.concept_id:
            self.concept_id = build_concept_id(self.domain_path, self.kind, self.title)
