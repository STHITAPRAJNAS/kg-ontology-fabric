"""
Reads the pages of a tenant in parts, so that memory does not grow with the amount of text.

First the passages of a knowledge base are sorted into pages by their metadata alone. Then the texts are
read, a few hundred pages at a time. Of each page only its `PageRecord` and its `PageFacts` are kept, and
the text is read again for the few pages that need it: possible copies, and pages the LLM will read.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np

from .adapters.pgvector_store import PgVectorStorePort
from .models import PageMetadataMapping, VectorChunkRecord, VectorKBRegistration
from .page_assembler import AssemblyReport, PageRecord, iter_pages_with_text, page_id_of
from .page_scorer import NearCopies, PageFacts, page_shingles, read_page
from .vector_clustering import run_blocking

PASSAGES_AT_ONCE = 2000
SHINGLES_KEPT = 16_000_000  # 128 MB

PageKey = tuple[str, str]  # (kb_id, page_id)


@dataclass
class KBPages:
    pages: list[PageRecord] = field(default_factory=list)
    facts: list[PageFacts] = field(default_factory=list)
    passages: int = 0
    zero_model_docs: set[str] = field(default_factory=set)  # code, tables and OKF files need no LLM


@dataclass
class TenantPages:
    pages: list[PageRecord]
    facts: list[PageFacts]
    copies: dict[int, int]
    passages: int
    zero_model_docs: dict[str, set[str]]


@dataclass
class LoadedPages:
    texts: dict[str, str] = field(default_factory=dict)  # by "kb_id::page_id"
    passages: dict[PageKey, list[VectorChunkRecord]] = field(default_factory=dict)  # in reading order


@dataclass
class KeptPages:
    """What a job keeps between its batches. Only knowledge bases that changed are read again."""

    kbs: dict[str, tuple[str, KBPages]] = field(default_factory=dict)
    copies: tuple[list[str], dict[int, int]] | None = None
    picked: LoadedPages = field(default_factory=LoadedPages)


_ALL_FIELDS = set(PageRecord.model_fields)


def _compact(page: PageRecord) -> PageRecord:
    """
    The same record in less than half the memory. Thousands of pages have the same space, author or
    readers, so one copy of each is kept, and one note for all of them that every field is set.
    """
    values = {
        name: sys.intern(v) if isinstance(v, str) else [sys.intern(x) for x in v] if isinstance(v, list) and name != "chunk_ids" else v
        for name, v in page
    }
    return PageRecord.model_construct(_ALL_FIELDS, **values)


def _in_parts(pages: Iterable[Sequence[str]]) -> Iterator[list[str]]:
    """Passage ids of whole pages, about `PASSAGES_AT_ONCE` at a time."""
    part: list[str] = []
    for chunk_ids in pages:
        if part and len(part) + len(chunk_ids) > PASSAGES_AT_ONCE:
            yield part
            part = []
        part.extend(chunk_ids)
    if part:
        yield part


class PageReader:
    def __init__(
        self,
        store: PgVectorStorePort,
        tenant_id: str,
        registrations: Mapping[str, VectorKBRegistration],
        kept: KeptPages | None = None,
    ) -> None:
        self._store = store
        self._tenant = tenant_id
        self._regs = registrations
        self._kept = kept
        # Of the first pages, so that small tenants need not read a text twice to compare copies
        self._shingles: dict[PageKey, np.ndarray] = {}
        self._shingles_left = SHINGLES_KEPT

    async def _sort_into_pages(self, kb_id: str, seen: KBPages, zero_model: bool = False) -> dict[str, list[str]]:
        """Passage ids by page id. Passages that need no LLM are left out, unless `zero_model`."""
        reg = self._regs.get(kb_id)
        mapping = reg.page_mapping if reg is not None else PageMetadataMapping()
        by_page: dict[str, list[str]] = {}
        async with aclosing(self._store.iter_passage_heads(kb_id, self._tenant)) as batches:  # type: ignore[type-var]
            async for heads in batches:
                seen.passages += len(heads)
                for head in heads:
                    if not zero_model and head.metadata.get("zero_model_parsed") is True:
                        seen.zero_model_docs.add(head.doc_id)
                    else:
                        by_page.setdefault(page_id_of(head.metadata, head.doc_id, mapping), []).append(head.chunk_id)
        return by_page

    async def _read(
        self, kb_id: str, seen: KBPages, take: Callable[[PageRecord, str], None], resolve_reference_text: bool = True
    ) -> None:
        """Calls `take` with each page of the KB and its text, a part of the KB at a time."""

        def digest(chunks: list[VectorChunkRecord]) -> None:
            for page, text in iter_pages_with_text(kb_id, chunks, self._regs.get(kb_id), AssemblyReport()):
                take(_compact(page), text)

        by_page = await self._sort_into_pages(kb_id, seen)
        for part in _in_parts(by_page.values()):
            # In a thread: it takes seconds, and the job's heartbeat has to go on
            await run_blocking(digest, await self._store.fetch_passages(kb_id, self._tenant, part, resolve_reference_text))

    async def read_kb(self, kb_id: str) -> KBPages:
        out = KBPages()

        def take(page: PageRecord, text: str) -> None:
            shingles = page_shingles(page, text)
            out.pages.append(page)
            out.facts.append(read_page(page, text, shingles))
            if len(shingles) <= self._shingles_left:
                self._shingles_left -= len(shingles)
                self._shingles[(page.kb_id, page.page_id)] = shingles

        await self._read(kb_id, out, take)
        return out

    async def read_records(self, kb_id: str, resolve_reference_text: bool = True) -> list[PageRecord]:
        """The pages of one KB for those who do not score them."""
        pages: list[PageRecord] = []
        await self._read(kb_id, KBPages(), lambda page, _: pages.append(page), resolve_reference_text)
        return pages

    async def read_all(self, say: Callable[[str], None] = lambda _: None) -> TenantPages:
        kbs: list[KBPages] = []
        marks: list[str] = []
        for n, (kb_id, reg) in enumerate(self._regs.items(), start=1):
            say(f"reading the pages of knowledge base {n} of {len(self._regs)}")
            mark = None
            if self._kept is not None:
                # Taken before reading: a change during the reading makes the next batch read again
                mark = await self._store.kb_fingerprint(kb_id, self._tenant)
            if mark is None:
                kbs.append(await self.read_kb(kb_id))
                continue
            assert self._kept is not None
            mark = f"{mark}|{reg.page_mapping.model_dump_json()}|{reg.domain_tag}"
            before = self._kept.kbs.get(kb_id)
            if before is None or before[0] != mark:
                self._kept.picked.passages = {k: v for k, v in self._kept.picked.passages.items() if k[0] != kb_id}
                self._kept.kbs[kb_id] = before = (mark, await self.read_kb(kb_id))
            kbs.append(before[1])
            marks.append(f"{kb_id}|{mark}")

        pages = [p for kb in kbs for p in kb.pages]
        facts = [f for kb in kbs for f in kb.facts]
        if self._kept is not None and self._kept.copies is not None and marks and self._kept.copies[0] == marks:
            copies = self._kept.copies[1]
        else:
            say(f"comparing {len(pages)} pages")
            copies = await self._near_copies(pages, facts)
            if self._kept is not None and len(marks) == len(kbs):
                self._kept.copies = (marks, copies)
        return TenantPages(
            pages=pages,
            facts=facts,
            copies=copies,
            passages=sum(kb.passages for kb in kbs),
            zero_model_docs={kid: kb.zero_model_docs for kid, kb in zip(self._regs, kbs) if kb.zero_model_docs},
        )

    async def _near_copies(self, pages: Sequence[PageRecord], facts: Sequence[PageFacts]) -> dict[int, int]:
        near = await run_blocking(NearCopies, pages, facts)
        batches = near.batches()

        def decide(batch: list[tuple[int, int]], keys: dict[int, PageKey], texts: dict[str, str]) -> None:
            shingles = {i: self._shingles[key] for i, key in keys.items() if key in self._shingles}
            for i, (kb_id, page_id) in keys.items():
                if (text := texts.get(f"{kb_id}::{page_id}")) is not None:
                    shingles[i] = page_shingles(pages[i], text)
            near.decide(batch, shingles)

        while (batch := await run_blocking(next, batches, None)) is not None:
            keys = {i: (pages[i].kb_id, pages[i].page_id) for i in near.pages_needed(batch)}
            loaded = await self.load(pages[i] for i, key in keys.items() if key not in self._shingles)
            await run_blocking(decide, batch, keys, loaded.texts)
        self._shingles.clear()
        return near.found

    async def load_picked(self, pages: Iterable[PageRecord]) -> LoadedPages:
        """`load` for the pages the LLM will read. A job that keeps pages keeps these too, and no others."""
        wanted = list(pages)
        if self._kept is None:
            return await self.load(wanted)
        old = self._kept.picked
        out = await self.load(p for p in wanted if (p.kb_id, p.page_id) not in old.passages)
        for p in wanted:
            if (p.kb_id, p.page_id) in old.passages:
                out.passages[(p.kb_id, p.page_id)] = old.passages[(p.kb_id, p.page_id)]
                out.texts[f"{p.kb_id}::{p.page_id}"] = old.texts[f"{p.kb_id}::{p.page_id}"]
        self._kept.picked = out
        return out

    async def load(self, pages: Iterable[PageRecord]) -> LoadedPages:
        """
        Texts and passages of these pages. A page is left out if its text or its readers changed since it
        was scored: nobody has checked yet who may read the new text. The next build takes it up.
        """
        out = LoadedPages()

        def digest(kb_id: str, chunks: list[VectorChunkRecord]) -> None:
            by_id = {c.chunk_id: c for c in chunks}
            for page, text in iter_pages_with_text(kb_id, chunks, self._regs.get(kb_id), AssemblyReport()):
                scored = wanted.get(page.page_id)
                if scored is None or (scored.content_sha256, scored.acl_groups) != (page.content_sha256, page.acl_groups):
                    continue
                out.texts[f"{kb_id}::{page.page_id}"] = text
                out.passages[(kb_id, page.page_id)] = [by_id[cid] for cid in page.chunk_ids]

        for kb_id, group in groupby(sorted(pages, key=lambda p: p.kb_id), key=lambda p: p.kb_id):
            wanted = {p.page_id: p for p in group}
            for part in _in_parts(p.chunk_ids for p in wanted.values()):
                await run_blocking(digest, kb_id, await self._store.fetch_passages(kb_id, self._tenant, part))
        return out

    async def find(self, keys: Iterable[PageKey]) -> dict[PageKey, str]:
        """Current texts of a few pages. Pages that are gone are left out."""
        texts: dict[PageKey, str] = {}
        for kb_id, group in groupby(sorted(keys), key=lambda k: k[0]):
            if kb_id not in self._regs:
                continue
            by_page = await self._sort_into_pages(kb_id, KBPages(), zero_model=True)
            for part in _in_parts(by_page[pid] for _, pid in group if pid in by_page):
                chunks = await self._store.fetch_passages(kb_id, self._tenant, part)
                for page, text in iter_pages_with_text(kb_id, chunks, self._regs[kb_id], AssemblyReport()):
                    texts[(kb_id, page.page_id)] = text
        return texts
