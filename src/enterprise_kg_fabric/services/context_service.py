"""
One call that gives another agent the context for a question. It finds, filters, cites and packs. It
never writes an answer, calls no LLM, and never runs a query on a data source: tables are returned as
pointers for the agent to use with its own rights.
"""
from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from ..adapters.graph_stores import graph_missing
from .. import concept_flow
from ..catalog_ingestor import values_text
from ..auth import get_current_principal
from ..graph_analytics import _is_acl_allowed as is_acl_allowed
from ..concept_retrieval import normalize_concept_surface, query_content_tokens
from ..models import (
    ConceptConflict,
    EvidenceCitation,
    EvidenceItem,
    GraphRAGQueryRequest,
    OntologyStatus,
    QueryMissRecord,
)

from ..vector_clustering import run_blocking
from ..query_demand import REPORTED_HELPFUL, REPORTED_UNHELPFUL, caller_hash

if TYPE_CHECKING:
    from ..service import EnterpriseKGOntologyService

CHARS_PER_TOKEN = 4
CATALOG_DOMAIN = "data_catalog"
MAX_MATCHING_TABLES = 5
TABLE_SHARE = 0.3  # of the pack, so that tables do not push out the text
MAX_FACTS = 8  # The best ones. More of them take the room of the passages that hold the answer
ONLY_TABLES_SHARE = 0.9  # if there is no other text
MAX_COLUMN_DETAILS = 30
ONLY_TABLES = "only_tables"  # no text is about it, but a table fits
_TABLE_PAGE = re.compile(r"\bTable (\S+)$")


class ContextRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    query: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(
        default=6000, ge=200, le=32000,
        description="Upper limit for the text of the pack. Take 12000 or more when the answer is likely spread over several documents or teams.",
    )
    depth: Literal["focused", "wide"] = Field(
        default="focused",
        description="focused: stop at the concept that answers the question. wide: also add related facts and passages.",
    )
    domain_filter: list[str] | None = None
    kb_filter: list[str] | None = None
    as_of_iso: str | None = Field(default=None, description="Facts as they were at this time.")
    include_drafts: bool = Field(default=True, description="False leaves out concepts no steward has approved.")
    caller_acl_groups: list[str] | None = None


class ContextFeedback(BaseModel):
    tenant_id: str = "enterprise_default"
    query: str = Field(min_length=1, max_length=4000, description="The question you asked get_context.")
    helpful: bool = Field(description="Did the context hold what the question needed?")
    note: str = Field(default="", max_length=500, description="What was missing or wrong, in one sentence.")
    chunk_ids: list[str] = Field(default_factory=list, max_length=5, description="`chunk_id` of the sources that held the answer.")
    caller_acl_groups: list[str] | None = None


class ContextGap(BaseModel):
    question: str
    times: int
    callers: int
    reasons: list[str]
    notes: list[str]
    last_asked: str


class ContextItem(BaseModel):
    ref: int = Field(description="Cite this item as [ref].")
    kind: Literal["definition", "fact", "passage", "theme"]
    text: str
    concept_id: str = ""
    domain: str = ""
    trust: str = "unverified"
    status: str = ""
    stale: bool = False
    sources: list[EvidenceCitation] = Field(default_factory=list)


class ColumnPointer(BaseModel):
    name: str
    data_type: str = ""
    key: bool = False
    description: str = ""
    values: list[str] = Field(default_factory=list, description="A few values, to see how they are written.")
    all_values: bool = Field(default=False, description="True if `values` holds every value of the column.")


class TablePointer(BaseModel):
    name: str
    resource: str = Field(default="", description="Where the table lives, such as databricks://catalog.schema.table.")
    description: str = ""
    columns: list[str] = Field(default_factory=list)
    column_details: list[ColumnPointer] = Field(
        default_factory=list, description="Type, meaning and example values of the columns that fit the question best."
    )
    joins: list[str] = Field(default_factory=list, description="How to join it, such as orders.customer_id = customers.id.")
    why: str = ""


class OntologyTerm(BaseModel):
    name: str
    description: str
    parent: str = ""
    synonyms: list[str] = Field(default_factory=list)
    policies: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)


GRAPH_MISSING = "Note: the graph cannot be reached right now. Passages are complete, but facts and tables may be missing."


class ContextPack(BaseModel):
    query: str
    answerable: bool = Field(
        description="False: nothing here is about the question. Say so instead of guessing. True: these are the closest "
        "passages. Check that they hold the answer, and say so if they do not."
    )
    reason: str = ""
    items: list[ContextItem] = Field(default_factory=list)
    conflicts: list[ConceptConflict] = Field(default_factory=list)
    tables: list[TablePointer] = Field(default_factory=list)
    ontology: list[OntologyTerm] = Field(default_factory=list)
    knowledge_bases: list[str] = Field(default_factory=list)
    left_out: int = Field(default=0, description="Items dropped to stay under max_tokens.")
    hint: str = Field(default="", description="What to do if the pack does not hold the whole answer.")
    approx_tokens: int = 0
    text: str = Field(default="", description="The same pack as Markdown, ready for a prompt.")


def _words(name: str) -> list[str]:
    """`lake.student_club.zipCode` -> lake, student, club, zip, code. A plural counts as the singular."""
    parts = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower())
    return [w for p in parts for w in ({p, p.rstrip("s")} if len(p) > 3 else {p}) if len(w) >= 3]


def _names_in(query: str, names: Iterable[str]) -> bool:
    padded = f" {normalize_concept_surface(query)} "
    for n in names:
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).replace("_", " ")
        norm = normalize_concept_surface(words)
        if len(norm) > 2 and (f" {norm} " in padded or f" {norm}s " in padded):
            return True
    return False


class ContextService:
    def __init__(self, service: EnterpriseKGOntologyService) -> None:
        self.svc = service

    async def get_context(self, req: ContextRequest) -> ContextPack:
        noted: list[str] = []
        token = graph_missing.set(noted)
        try:
            pack = await self._get_context(req)
        finally:
            graph_missing.reset(token)
        if noted:
            pack.hint = f"{GRAPH_MISSING} {pack.hint}".strip()
            pack.text = f"{pack.text.rstrip()}\n\n{GRAPH_MISSING}\n"
        return pack

    async def _get_context(self, req: ContextRequest) -> ContextPack:
        tenant, acls = self.svc.security.enforce_principal(req.tenant_id, req.caller_acl_groups, required_role="reader")
        base = GraphRAGQueryRequest(
            tenant_id=tenant, query=req.query, caller_acl_groups=acls, domain_filter=req.domain_filter,
            kb_filter=req.kb_filter, as_of_iso=req.as_of_iso, use_adaptive_routing=True, synthesize_with_llm=False,
            top_k_chunks=min(50, max(8, req.max_tokens * CHARS_PER_TOKEN // 700)),  # about what fits
        )
        # Three independent lookups, so nobody waits for one before the next starts
        resp, matching, terms = await asyncio.gather(
            self.svc.query_graph_rag(base, llm=False), self._matching_tables(tenant, acls, req), self._terms(tenant, acls, req.query)
        )
        evidence = list(resp.evidence)
        answerable, reason = resp.answerable, resp.fallback_reason
        if not evidence and not reason:  # a tenant without concepts: the routes do not judge their own results
            evidence = self._judge(req.query, resp)
            answerable = bool(evidence)
            reason = "" if evidence else concept_flow.INSUFFICIENT_EVIDENCE
        elif resp.concepts and not resp.graph_facts and req.as_of_iso is None and (req.depth == "wide" or all(e.kind == "concept" for e in evidence)):
            # A concept explains, and its source pages hold the details, so a definition never comes alone
            named = [await self.svc.get_concept(tenant, c.concept_id, caller_acl_groups=acls) for c in resp.concepts]
            seeds = [c for c in named if c is not None]
            more = await self.svc.rag_engine.query_related(base.model_copy(update={"use_adaptive_routing": False}), await self.svc.load_or_get_tbox(tenant), seeds)
            related = self._judge(req.query, more, [n for c in seeds for n in (c.title, *c.aliases)])
            behind = {(src.kb_id, src.page_id) for c in seeds for src in c.sources}
            related.sort(key=lambda e: e.kind == "chunk" and (e.citations[0].kb_id, e.citations[0].page_id) not in behind)
            evidence += related if req.depth == "wide" else [e for e in related if e.kind == "chunk"]

        conflicts = resp.conflicts
        if not req.include_drafts:
            evidence = [e for e in evidence if e.kind != "concept" or e.status == "stable"]
            left = {e.concept_id for e in evidence if e.concept_id}
            conflicts = [c for c in conflicts if set(c.concept_ids) <= left]
            if answerable and not evidence:
                answerable, reason = False, concept_flow.INSUFFICIENT_EVIDENCE

        pack = ContextPack(query=req.query, answerable=answerable, reason=reason, conflicts=conflicts)
        if answerable:
            shown = {e.concept_id for e in evidence if e.concept_id}
            pack.tables = await self._tables(tenant, acls, req, [c for c in resp.concepts if c.concept_id in shown], evidence)
        text_too = any(not _TABLE_PAGE.search(s.title or "") for e in evidence for s in e.citations)
        room = req.max_tokens * CHARS_PER_TOKEN * (TABLE_SHARE if text_too else ONLY_TABLES_SHARE)
        known = {t.name for t in pack.tables}
        for t in [t for t in matching if t.name not in known]:
            if len(render_table(t)) > room:
                t.column_details = []  # names only
            room -= len(render_table(t))
            if room < 0 and pack.tables:
                break
            pack.tables.append(t)
        if pack.tables and not pack.answerable:
            pack.answerable, pack.reason = True, ONLY_TABLES
        pack.ontology = terms
        if req.depth != "wide":
            facts = [e for e in evidence if e.kind == "graph_fact"]
            evidence = [e for e in evidence if e.kind != "graph_fact" or e in facts[:MAX_FACTS]]
            pack.left_out += max(0, len(facts) - MAX_FACTS)
        self._fill(pack, await self._read_on(tenant, acls, req, evidence) if pack.answerable else evidence, req.max_tokens)
        return pack

    async def record_feedback(self, fb: ContextFeedback) -> dict[str, Any]:
        """
        Changes no ranking and no concept. A question that failed goes on the list for the stewards. A
        page that three different callers needed is picked earlier in the next concept build.
        """
        tenant, acls = self.svc.security.enforce_principal(fb.tenant_id, fb.caller_acl_groups, required_role="reader")
        principal = get_current_principal()
        seen = await self.svc.vector_store.fetch_chunks_by_ids(tenant, fb.chunk_ids, caller_acl_groups=acls) if fb.chunk_ids else []
        scrub = self.svc.question_redactor.scrub
        await self.svc.vector_store.record_query_miss(
            QueryMissRecord(
                miss_id=uuid.uuid4().hex, tenant_id=tenant, question=scrub(fb.query)[:1000], caller_hash=caller_hash(tenant, principal.subject if principal else "local"),
                fallback_reason=REPORTED_HELPFUL if fb.helpful else REPORTED_UNHELPFUL, chunk_keys=[f"{c.kb_id}::{c.chunk_id}" for c in seen], acl_groups=acls, note=scrub(fb.note),
            )
        )  # fmt: skip
        return {"recorded": True, "passages_counted": len(seen)}

    async def gaps(self, tenant_id: str, limit: int = 50) -> list[ContextGap]:
        """Questions that the knowledge here did not answer, most callers first. Holds questions of other people."""
        tenant, _ = self.svc.security.enforce_principal(tenant_id, required_role="admin")
        groups: dict[str, list[QueryMissRecord]] = {}
        for m in await self.svc.vector_store.list_query_misses(tenant, limit=5000):
            if m.fallback_reason in (concept_flow.INSUFFICIENT_EVIDENCE, REPORTED_UNHELPFUL):
                groups.setdefault(normalize_concept_surface(m.question), []).append(m)
        out = [
            ContextGap(
                question=ms[0].question, times=len(ms), callers=len({m.caller_hash for m in ms}), reasons=sorted({m.fallback_reason for m in ms}),
                notes=list(dict.fromkeys(m.note for m in ms if m.note))[:5], last_asked=max(m.created_at for m in ms),
            )
            for ms in groups.values()
        ]
        return sorted(out, key=lambda g: (-g.callers, -g.times, g.question))[:limit]

    def _judge(self, query: str, resp: Any, also_named: Sequence[str] = ()) -> list[EvidenceItem]:
        seeds = concept_flow.named_seed_surfaces(query, resp.seed_entities_matched, ())
        seeds |= {normalize_concept_surface(n) for n in also_named}
        themes = [
            EvidenceItem(
                kind="community", text=str(c.get("summary") or c.get("title") or ""),
                citations=[EvidenceCitation(kb_id=str(k)) for k in c.get("contributing_kb_ids", [])],
            )
            for c in resp.community_summaries_used
        ]
        return [
            *concept_flow.graph_evidence(resp.graph_facts, seeds),
            *themes,
            *concept_flow.chunk_evidence(query, resp.chunk_contexts, self.svc.rag_engine.reranker),
        ]

    async def _read_on(
        self, tenant: str, acls: list[str] | None, req: ContextRequest, evidence: list[EvidenceItem]
    ) -> list[EvidenceItem]:
        """
        After the first few passages, the rest of the best documents, and then the other passages. The search
        finds the right document more often than the right part of it: on EnterpriseRAG-Bench, packs of
        6,000 tokens held 28% of the facts of the answers without this and 61% with it.
        """
        passages = [e for e in evidence if e.kind == "chunk" and e.citations]
        first = passages[: 3 if req.max_tokens < 4000 else 5]
        best: dict[tuple[str, str], EvidenceItem] = {}
        for e in passages:
            best.setdefault((e.citations[0].kb_id, e.citations[0].page_id), e)
        known = {e.citations[0].chunk_id: e for e in passages}
        used = {e.citations[0].chunk_id for e in first}
        more: list[EvidenceItem] = []
        for hit in list(best.values())[: max(1, req.max_tokens // 3000)]:
            source = hit.citations[0]
            ids = await self.svc.vector_store.fetch_document_chunk_ids(tenant, source.chunk_id)
            if source.chunk_id not in ids:
                continue
            at = ids.index(source.chunk_id)
            around = [c for _, c in sorted(enumerate(ids), key=lambda x: (abs(x[0] - at), x[0])) if c not in used]
            chunks = await self.svc.vector_store.fetch_chunks_by_ids(
                tenant, [c for c in around if c not in known], kb_filter=req.kb_filter, domain_filter=req.domain_filter, caller_acl_groups=acls
            )
            text = {c.chunk_id: c.text for c in chunks}
            for cid in around:
                if cid in known:
                    more.append(known[cid])
                elif cid in text:
                    more.append(hit.model_copy(update={"text": text[cid], "citations": [source.model_copy(update={"chunk_id": cid})]}))
                used.add(cid)
        rest = [e for e in passages if e.citations[0].chunk_id not in used]
        return [*(e for e in evidence if e.kind != "chunk"), *first, *more, *rest]

    async def _tables(
        self, tenant: str, acls: list[str] | None, req: ContextRequest, cards: Sequence[Any], evidence: Sequence[EvidenceItem]
    ) -> list[TablePointer]:
        """Tables the pages behind the concepts name, if the caller may see them in the catalog."""
        wanted: dict[str, str] = {}
        for card in cards:
            rec = await self.svc.get_concept(tenant, card.concept_id, caller_acl_groups=acls)
            for name in rec.data_refs if rec is not None else []:
                wanted.setdefault(name.lower(), f"Named by the sources of '{rec.title}'")
        out: dict[str, TablePointer] = {}
        for name, why in list(wanted.items())[:20]:
            hits = await self.svc.rag_engine.graph_store.search_entities_indexed(
                tenant_id=tenant, query=name, limit=25, include_quarantined=False, caller_acl_groups=acls
            )
            fits = {
                e.entity_id: e
                for e in hits
                if e.ontology_class == "DataTable"
                and is_acl_allowed(e.acl_groups, acls)
                and (e.canonical_name.lower() == name or e.canonical_name.lower().endswith(f".{name}"))
            }
            if len(fits) != 1:  # unknown, hidden, or it could be several tables
                continue
            table = next(iter(fits.values()))
            if table.entity_id not in out:
                out[table.entity_id] = await self._pointer(tenant, acls, table, why)
        return list(out.values())

    async def _matching_tables(self, tenant: str, acls: list[str] | None, req: ContextRequest) -> list[TablePointer]:
        """
        Tables whose catalog page fits the question. They have a search of their own: a catalog page is
        short and holds names only, so in one list with documents it hardly ever comes first.
        """
        if req.domain_filter:
            return []
        vec = await run_blocking(self.svc.embedding_provider.embed_text, req.query, self.svc.rag_engine.canonical_dim)
        hits = await self.svc.vector_store.hybrid_search_chunks(
            tenant_id=tenant, query_text=req.query, query_embedding=vec, top_k=15, kb_filter=req.kb_filter,
            domain_filter=[CATALOG_DOMAIN], caller_acl_groups=acls,
        )
        names = list(dict.fromkeys(m.group(1) for h in hits for m in [_TABLE_PAGE.search(h.metadata.get("title") or "")] if m))
        # A catalog page holds hardly any words of a question, even when the table is right. What counts is
        # whether the question names a table or schema.
        asked = {w[:5] for t in query_content_tokens(req.query) for w in _words(t)}
        # A caller that names the knowledge bases has chosen them already.
        if not req.kb_filter and not any(asked & {w[:5] for w in _words(n)} for n in names[:MAX_MATCHING_TABLES]):
            return []
        out: list[TablePointer] = []
        for name in names:
            if len(out) == MAX_MATCHING_TABLES:
                break
            found = await self.svc.rag_engine.graph_store.search_entities_indexed(
                tenant_id=tenant, query=name, limit=5, include_quarantined=False, caller_acl_groups=acls
            )
            table = next((e for e in found if e.ontology_class == "DataTable" and e.canonical_name == name and is_acl_allowed(e.acl_groups, acls)), None)
            if table is not None:
                out.append(await self._pointer(tenant, acls, table, "Its catalog page fits the question", asked))
        return out

    async def _pointer(self, tenant: str, acls: list[str] | None, table: Any, why: str, asked: set[str] | None = None) -> TablePointer:
        facts, _ = await self.svc.rag_engine.graph_store.expand_k_hop_subgraph(
            tenant_id=tenant, seed_entity_ids=[table.entity_id], max_hops=1, caller_acl_groups=acls
        )
        prefix = table.canonical_name.lower() + "."
        found: dict[str, tuple[int, ColumnPointer]] = {}
        for f in facts:
            if f.source_name != table.canonical_name or f.predicate != "HAS_COLUMN":
                continue
            q = f.qualifiers
            name = f.target_name[len(prefix):] if f.target_name.lower().startswith(prefix) else f.target_name
            found[name] = (
                int(q.get("position") or 0),
                ColumnPointer(
                    name=name, data_type=str(q.get("data_type") or ""), key=bool(q.get("is_primary_key")), description=" ".join(str(q.get("comment") or "").split())[:600],
                    values=[str(v) for v in q.get("sample_values") or []], all_values=bool(q.get("all_values")),
                ),
            )
        ordered = [c for _, c in sorted(found.values(), key=lambda x: (x[0], x[1].name))]
        columns = [c.name for c in ordered]
        details = [c for c in ordered if c.description or c.values]
        if len(ordered) > MAX_COLUMN_DETAILS:

            def fits(c: ColumnPointer) -> int:
                return len((asked or set()) & {w[:5] for w in _words(" ".join([c.name, c.description, *c.values]))}) + c.key

            details = sorted(details, key=lambda c: -fits(c))[:MAX_COLUMN_DETAILS]
            details = [c for c in ordered if any(c is d for d in details)]
        joins = sorted(
            {
                f"{f.source_name}.{f.qualifiers['from_column']} = {f.target_name}.{f.qualifiers['to_column']}"
                + (f" (not declared, {float(f.qualifiers['matching_values']):.0%} of the checked values match)" if f.qualifiers.get("matching_values") else "")
                for f in facts
                if f.predicate == "JOINS_WITH" and f.qualifiers.get("from_column") and f.qualifiers.get("to_column") and (f.qualifiers.get("matching_values") or not f.qualifiers.get("inferred"))
            }
        )
        return TablePointer(
            name=table.canonical_name, resource=str(table.properties.get("resource") or ""),
            description="" if (about := " ".join(str(table.properties.get("description") or table.summary or "").split())).endswith(f" table {table.canonical_name}.") else about[:300],
            columns=columns[:200], column_details=details, joins=joins[:12], why=why,
        )

    async def _terms(self, tenant: str, acls: list[str] | None, query: str) -> list[OntologyTerm]:
        """Approved classes that the question names, with their rules."""
        tbox = await self.svc.visible_tbox(tenant, acls)
        out = []
        for name, c in sorted(tbox.classes.items()):
            if c.status != OntologyStatus.APPROVED or not c.description or not _names_in(query, [name, *c.synonyms]):
                continue
            rules = []
            for r in c.relation_rules:
                how = (
                    f"exactly {r.min_count}" if r.min_count is not None and r.min_count == r.max_count
                    else " and ".join(x for x in (f"at least {r.min_count}" if r.min_count else "", f"at most {r.max_count}" if r.max_count is not None else "") if x)
                )
                if how:
                    rules.append(f"{r.predicate}: {how} {' or '.join(r.target_classes)}")
                if r.differs_from:
                    rules.append(f"{r.predicate} must differ from {r.differs_from}")
            rules += [f"{p.name} is required" for p in c.property_rules if p.required]
            out.append(
                OntologyTerm(
                    name=name, description=c.description, parent=c.parent_class or "", synonyms=c.synonyms,
                    policies=c.policies, rules=rules,
                )
            )
        return out[:5]

    @staticmethod
    def _fill(pack: ContextPack, evidence: Sequence[EvidenceItem], max_tokens: int) -> None:
        """Adds items in order of trust until the text is as long as allowed. Disagreements always stay."""
        room = max_tokens * CHARS_PER_TOKEN
        kinds: dict[str, Any] = {"concept": "definition", "graph_fact": "fact", "community": "theme", "chunk": "passage"}
        order = {"concept": 0, "graph_fact": 1, "community": 2, "chunk": 3}
        seen: set[str] = set()
        passages_left_out = 0
        pack.text = render_pack(pack)
        for e in sorted(evidence, key=lambda x: order[x.kind]):
            body = " ".join(e.text.split()) if e.kind != "chunk" else e.text.strip()
            if not body or body in seen:
                continue
            seen.add(body)
            item = ContextItem(
                ref=len(pack.items) + 1, kind=kinds[e.kind], text=body, concept_id=e.concept_id, domain=e.domain_path,
                trust=e.trust, status=e.status, stale=e.stale, sources=e.citations,
            )
            pack.items.append(item)
            text = render_pack(pack)
            if len(text) > room:
                if len(pack.items) == 1:  # one long passage is better than none
                    item.text = body[: max(200, len(body) - (len(text) - room))].rstrip() + " …"
                    pack.text = render_pack(pack)
                else:
                    pack.items.pop()
                    pack.left_out += 1
                    passages_left_out += e.kind == "chunk"
                continue
            pack.text = text
        pack.knowledge_bases = sorted({s.kb_id for i in pack.items for s in i.sources if s.kb_id})
        documents = {(s.kb_id, s.page_id) for i in pack.items if i.kind == "passage" for s in i.sources[:1]}
        if passages_left_out and len(documents) > 1:
            pack.hint = (
                f"{passages_left_out} more passages fit the question and did not fit into max_tokens={max_tokens}. "
                "If a part of the answer is missing, ask again with a higher max_tokens."
            )
        pack.approx_tokens = (len(pack.text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


_HEADS = (("definition", "Definitions and rules"), ("fact", "Facts"), ("theme", "Themes"), ("passage", "Passages"))


def render_table(tb: TablePointer) -> str:
    lines = [f"- `{tb.name}` {tb.resource}".rstrip() + (f": {tb.description}" if tb.description else "")]
    for c in tb.column_details:
        kind = " ".join(x for x in (c.data_type, "key" if c.key else "") if x)
        about = " ".join(x for x in (" ".join(c.description.split()), values_text(c.values, c.all_values) if c.values else "") if x)
        lines.append(f"  - `{c.name}`" + (f" ({kind})" if kind else "") + (f": {about}" if about else ""))
    told = {c.name for c in tb.column_details}
    if rest := [c for c in tb.columns if c not in told]:
        lines.append(f"  - {'More columns' if told else 'Columns'}: {', '.join(rest)}")
    return "\n".join([*lines, *(f"  - Join: {j}" for j in tb.joins)])


def render_pack(pack: ContextPack) -> str:
    lines = [f"# Context for: {' '.join(pack.query.split())}", ""]
    if not pack.answerable:
        lines += ["**There is not enough evidence here to answer this question.**", ""]
    if pack.conflicts:
        lines.append("## These sources disagree. Give both sides.")
        for cf in pack.conflicts:
            lines += [f'- `{cid}`: "{q}"' for cid, q in sorted(cf.quotes.items())]
        lines.append("")
    for kind, head in _HEADS:
        items = [i for i in pack.items if i.kind == kind]
        if items:
            lines.append(f"## {head}")
            for i in items:
                labels = [i.domain, i.trust if kind == "definition" else "", "draft" if i.status == "draft" else "", "may be out of date" if i.stale else ""]
                tag = ", ".join(x for x in labels if x)
                lines.append(f"- [{i.ref}] {i.text}" + (f" ({tag})" if tag else ""))
            lines.append("")
    if pack.ontology:
        lines.append("## Terms")
        for t in pack.ontology:
            lines.append(f"- **{t.name}**" + (f" (a kind of {t.parent})" if t.parent else "") + f": {t.description}")
            lines += [f"  - {r}" for r in t.rules]
            lines += [f"  - Governed by: {p}" for p in t.policies]
        lines.append("")
    if pack.tables:
        lines.append("## Tables (pointers only, nothing was queried)")
        for tb in pack.tables:
            lines.append(render_table(tb))
        lines.append("")
    sources = [(i.ref, s) for i in pack.items for s in i.sources[:1]]
    if sources:
        lines.append("## Sources")
        lines += [f"[{n}] {s.title or s.page_id or s.kb_id} {s.url}".rstrip() for n, s in sources]
    return "\n".join(lines).strip()
