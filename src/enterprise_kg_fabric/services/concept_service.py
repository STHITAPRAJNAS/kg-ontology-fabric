"""
OKF Concept orchestration, domain-steward review, and dual-steward conflict resolution (Tasks 15–16).
"""
from __future__ import annotations

import asyncio
import copy
import uuid
from collections import deque
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from ..acl import combine_acls
from ..adapters.pgvector_store import PgVectorStorePort
from ..auth import AuthPrincipal, get_current_principal, principal_is_domain_steward
from ..call_watch import NO_ANSWER, CallWatch
from ..concept_matcher import match_concepts
from ..concept_models import (
    ConceptClaim,
    ConceptConflict,
    ConceptGroup,
    ConceptRecord,
    ConceptSection,
    VerificationEvent,
    table_mentions,
)
from ..concept_writer import ConceptWriter, _has_polarity_flip, missing_runbook_steps
from ..llm_budget import LLMBudget
from ..models import OntologyAuditEntry, RawDocumentInput, normalize_domain_path, utc_now_iso
from ..okf_bundles import _is_acl_visible
from ..page_assembler import PageRecord, assemble_pages, page_text
from ..page_kind_resolver import ResolvedKind, resolve_unclear_kinds
from ..page_scorer import PageKind, PageScore
from ..promotion_policy import PromotionPolicy
from ..provenance_verifier import _locate_verbatim_or_ws_normalized
from ..vector_clustering import EmbeddingProvider, run_blocking
from .contracts import OntologyGovernanceContract, ServiceSecurityGuard

# One message for "missing", "hidden" and "not yours", so a refusal never confirms that a concept exists.
_DENIED_MSG = "Forbidden: concept not found, or you are not a steward with access to all of its sources."
_ACL_SPLIT_HIDDEN_GROUP = "__acl_conflict_hidden__"
REWRITE_QUEUED = "rewrite_queued"


def _needs_rebuild(concept: ConceptRecord) -> bool:
    return (
        concept.draft_reason in {"acl_split_queued", REWRITE_QUEUED}
        or _ACL_SPLIT_HIDDEN_GROUP in concept.acl_groups
    )


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = ts.strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return datetime.fromisoformat(f"{s}T00:00:00+00:00")
        dt = datetime.fromisoformat(s.upper().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class ConceptService:
    """
    Bounded-context service managing OKF `ConceptRecord` synthesis, domain-steward review,
    cross-domain `ConceptConflict` resolution, and incremental source/ACL updates.
    """

    def __init__(
        self,
        *,
        vector_store: PgVectorStorePort,
        embedding_provider: EmbeddingProvider,
        governance: OntologyGovernanceContract,
        security: ServiceSecurityGuard | None = None,
        llm_extractor: Any | None = None,
        promotion_policy: PromotionPolicy | None = None,
        concept_writer: ConceptWriter | None = None,
        llm_concurrency: int = 1,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.governance = governance
        self.security = security or ServiceSecurityGuard()
        self.llm_extractor = llm_extractor
        self.promotion_policy = promotion_policy or PromotionPolicy.load()
        self.writer = concept_writer or ConceptWriter(llm_extractor=llm_extractor)
        self.queued_splits: dict[str, set[str]] = {}
        self.save_every = 10
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.progress: dict[str, str] = {}  # what a build of this tenant does now

    async def _written_here(self, tenant_id: str) -> list[ConceptRecord]:
        """All concepts that builds wrote. Those of a team's own OKF bundle change only with the bundle."""
        found = await self.vector_store.list_concepts(
            tenant_id, caller_acl_groups=None, include_shared=False, include_hidden_internal=True
        )
        return [c for c in found if not c.origin]

    async def save_bundle_concepts(self, docs: Sequence[RawDocumentInput]) -> int:
        """
        Stores the concepts of an imported OKF bundle. One that a build already wrote under the same
        title and domain, as when the service reads back its own export, is left as it is.
        """
        by_tenant: dict[str, list[RawDocumentInput]] = {}
        for d in docs:
            if d.metadata.get("okf_bundle_id"):
                by_tenant.setdefault(d.tenant_id, []).append(d)
        saved = 0
        for tenant, group in by_tenant.items():
            taken = {(c.domain_path, c.title.strip().lower()) for c in await self._written_here(tenant) if c.status != "deprecated"}
            new = [ConceptRecord.model_validate(d.okf_concept) for d in group if d.okf_concept]
            new = [c for c in new if (c.domain_path, c.title.strip().lower()) not in taken]
            keep = {c.concept_id for c in new}
            pages = {(d.kb_id, d.doc_id) for d in group}
            await self.delete_bundle_concepts(tenant, lambda c: c.concept_id not in keep and bool(pages & {(s.kb_id, s.page_id) for s in c.sources}))
            if new:
                await self.vector_store.save_concepts(new)
            saved += len(new)
        return saved

    async def delete_bundle_concepts(self, tenant_id: str, gone: Callable[[ConceptRecord], bool]) -> int:
        found = await self.vector_store.list_concepts(
            tenant_id, caller_acl_groups=None, include_shared=False, include_hidden_internal=True
        )
        out = [c.concept_id for c in found if c.origin and gone(c)]
        for cid in out:
            await self.vector_store.delete_concept(tenant_id, cid)
        return len(out)

    async def reconcile_concept_sources_and_acls(
        self,
        tenant_id: str,
        current_pages: Mapping[tuple[str, str], PageRecord] | None = None,
        built_kbs: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """
        Zero-LLM-call reconciliation of permissions and deleted sources (Task 16):
          1. Applies permission changes FIRST without an LLM: recomputes `combine_acls` across
             each concept's live source pages; if `None`, hides the concept immediately and
             queues an ACL split for the next build.
          2. Removes claims citing deleted source pages, together with every text that may have been
             derived from them (description, headings, conflicts); if 0 claims remain, sets
             `status="deprecated"`.
          3. Never widens access to a kept concept unless it was built from exactly the text that is
             live now. Otherwise it keeps the stricter permissions and is queued for a rewrite.

        `built_kbs`: `current_pages` covers only these knowledge bases. Sources in others are not missing,
        they were just not read, and stay as they are.
        """
        if current_pages is None:
            regs = await self.vector_store.list_registered_kbs(tenant_id=tenant_id)
            regs_by_id = {kb.kb_id: kb for kb in regs}
            all_chunks = []
            for kb in regs:
                kb_chks = await self.vector_store.fetch_kb_chunks(
                    kb.kb_id,
                    only_unindexed_or_changed=False,
                    tenant_id=tenant_id,
                    resolve_reference_text=False,
                )
                for chk in kb_chks:
                    if chk.metadata.get("zero_model_parsed") is not True:
                        all_chunks.append(chk)
            assembled, _ = assemble_pages(all_chunks, regs_by_id)
            pages_map: dict[tuple[str, str], PageRecord] = {
                (p.kb_id, p.page_id): p for p in assembled
            }
        else:
            pages_map = dict(current_pages)

        existing = await self._written_here(tenant_id)
        if not existing:
            return {"updated": 0, "hidden_for_split": 0, "deprecated": 0}

        to_save: list[ConceptRecord] = []
        hidden_cnt = 0
        deprecated_cnt = 0
        purge_conflicts_of: set[str] = set()

        for concept in existing:
            changed = False
            surviving_sources = []
            deleted_sids: set[str] = set()
            sources_unchanged = True

            for src in concept.sources:
                if built_kbs is not None and src.kb_id not in built_kbs:
                    surviving_sources.append(src.model_copy(deep=True))
                    continue
                live_p = pages_map.get((src.kb_id, src.page_id))
                if live_p is None:
                    deleted_sids.add(src.source_id)
                    changed = True
                else:
                    upd_src = src.model_copy(deep=True)
                    if src.content_sha256 != live_p.content_sha256:
                        sources_unchanged = False
                    if list(upd_src.acl_groups) != list(live_p.acl_groups):
                        upd_src.acl_groups = list(live_p.acl_groups)
                        changed = True
                    surviving_sources.append(upd_src)

            updated = concept.model_copy(deep=True)
            updated.sources = surviving_sources
            if deleted_sids:
                purge_conflicts_of.add(updated.concept_id)
                updated.conflict_ids = []
                new_sections: list[ConceptSection] = []
                for sec in updated.sections:
                    rem_claims = [c for c in sec.claims if c.source_id not in deleted_sids]
                    if rem_claims:
                        # The old heading may paraphrase a removed claim
                        new_sections.append(
                            ConceptSection(
                                heading="Procedure" if sec.ordered else "Details",
                                claims=rem_claims,
                                ordered=sec.ordered,
                            )
                        )
                updated.sections = new_sections
                updated.data_refs = []  # they may come from the text that is gone
                updated.description = new_sections[0].claims[0].text if new_sections else ""
                # Meaning changed, so earlier reviews no longer cover this content (OKF v0.3 trust rule)
                updated.generated_at = self._next_generated_at(updated)
                if not new_sections:
                    if updated.status != "deprecated":
                        updated.status = "deprecated"
                        deprecated_cnt += 1
                    updated.draft_reason = ""
                    updated.content_sha256 = updated.compute_meaning_sha256()
                    to_save.append(updated)
                    continue
                updated.status = "draft"
                updated.draft_reason = REWRITE_QUEUED

            if updated.sources:
                recomputed_acl = combine_acls([s.acl_groups for s in updated.sources])
                if recomputed_acl is None:
                    if updated.acl_groups != [_ACL_SPLIT_HIDDEN_GROUP] or updated.draft_reason != "acl_split_queued":
                        updated.acl_groups = [_ACL_SPLIT_HIDDEN_GROUP]
                        updated.status = "draft"
                        updated.draft_reason = "acl_split_queued"
                        changed = True
                    self.queued_splits.setdefault(tenant_id, set()).add(updated.concept_id)
                    hidden_cnt += 1
                elif updated.acl_groups != recomputed_acl:
                    strict_acl = combine_acls([updated.acl_groups, recomputed_acl])
                    only_narrows = strict_acl == recomputed_acl
                    text_is_current = sources_unchanged and updated.draft_reason != REWRITE_QUEUED
                    if only_narrows or text_is_current:
                        updated.acl_groups = recomputed_acl
                        if updated.draft_reason == "acl_split_queued":
                            updated.draft_reason = ""
                        changed = True
                        self.queued_splits.get(tenant_id, set()).discard(updated.concept_id)
                    else:
                        kept_acl = strict_acl or [_ACL_SPLIT_HIDDEN_GROUP]
                        if updated.acl_groups != kept_acl or updated.draft_reason != REWRITE_QUEUED:
                            updated.acl_groups = kept_acl
                            updated.status = "draft"
                            updated.draft_reason = REWRITE_QUEUED
                            changed = True
                else:
                    self.queued_splits.get(tenant_id, set()).discard(updated.concept_id)

            if changed:
                updated.content_sha256 = updated.compute_meaning_sha256()
                to_save.append(updated)

        if to_save:
            await self.vector_store.save_concepts(to_save)
        if purge_conflicts_of:
            # Conflict quotes and summaries may repeat removed text. The rewrite detects them again.
            stale_ids = [
                conf.conflict_id
                for conf in await self.vector_store.list_concept_conflicts(
                    tenant_id, include_shared=False
                )
                if purge_conflicts_of & set(conf.concept_ids)
            ]
            if stale_ids:
                await self.vector_store.delete_concept_conflicts(tenant_id, stale_ids)

        return {
            "updated": len(to_save),
            "hidden_for_split": hidden_cnt,
            "deprecated": deprecated_cnt,
        }

    @staticmethod
    def _next_generated_at(concept: ConceptRecord) -> str:
        """Now, or just after the latest recorded generation or review if clocks disagree."""
        now_dt = datetime.now(timezone.utc)
        seen = [_parse_utc(concept.generated_at)] + [_parse_utc(v.at) for v in concept.verified]
        known = [dt for dt in seen if dt is not None]
        if known and now_dt <= max(known):
            now_dt = max(known) + timedelta(milliseconds=1)
        return _format_utc(now_dt)

    async def _retire_absorbed(
        self,
        tenant_id: str,
        existing: Sequence[ConceptRecord],
        current_ids: Collection[str],
        home_of_page: Mapping[tuple[str, str], str],
    ) -> None:
        """
        Removes a concept whose pages have all moved to other concepts, for example when two pages
        are found to explain one term. One that a person reviewed is kept as deprecated.
        """
        for old in existing:
            if old.concept_id in current_ids or old.status == "deprecated" or not old.sources:
                continue
            homes = {home_of_page.get((s.kb_id, s.page_id)) for s in old.sources}
            if None in homes:
                continue
            for home in homes:
                if await self.vector_store.get_concept(tenant_id, str(home)) is None:
                    break  # the replacement is not written yet
            else:
                if any(v.by.startswith("human:") for v in old.verified):
                    await self.vector_store.save_concepts(
                        [
                            old.model_copy(
                                update={
                                    "status": "deprecated",
                                    "superseded_by": sorted(str(h) for h in homes)[0],
                                }
                            )
                        ]
                    )
                else:
                    await self.vector_store.delete_concept(tenant_id, old.concept_id)

    async def pages_awaiting_rewrite(self, tenant_id: str) -> set[tuple[str, str]]:
        """Pages behind concepts that stay restricted until they are rebuilt from current text."""
        concepts = await self.vector_store.list_concepts(
            tenant_id, caller_acl_groups=None, include_shared=False, include_hidden_internal=True
        )
        return {
            (s.kb_id, s.page_id)
            for c in concepts
            if c.status != "deprecated" and _needs_rebuild(c)
            for s in c.sources
        }

    @staticmethod
    def _steward_can_see_all_sources(concept: ConceptRecord, principal: AuthPrincipal) -> bool:
        caller_acls = list(principal.acl_groups or [])
        if not _is_acl_visible(concept.acl_groups, caller_acls):
            return False
        for src in concept.sources:
            if not _is_acl_visible(src.acl_groups, caller_acls):
                return False
        return True

    async def _save_conflicts(self, tenant_id: str, detected: Sequence[ConceptConflict]) -> None:
        # Preserve existing resolution status when conflict pair was already resolved/accepted
        existing_confs = {
            c.conflict_id: c
            for c in await self.vector_store.list_concept_conflicts(
                tenant_id, include_shared=False
            )
        }
        merged_confs: list[ConceptConflict] = []
        for conf in detected:
            prev_c = existing_confs.get(conf.conflict_id)
            same_text = prev_c is not None and {
                cid: " ".join(q.split()) for cid, q in prev_c.quotes.items()
            } == {cid: " ".join(q.split()) for cid, q in conf.quotes.items()}
            if prev_c is not None and same_text:
                merged_confs.append(prev_c)
            elif prev_c is not None:
                # The disputed text changed: reopen it, but keep who said what before
                merged_confs.append(
                    conf.model_copy(update={"resolution_notes": list(prev_c.resolution_notes)})
                )
            else:
                merged_confs.append(conf)
        await self.vector_store.save_concept_conflicts(merged_confs)

    async def build_concepts_from_pages(
        self,
        tenant_id: str,
        pages: Sequence[PageRecord],
        scores: Sequence[PageScore] | Mapping[str, PageScore],
        texts: Mapping[str, str],
        budget: LLMBudget | None = None,
        *,
        prior_page_signatures: Mapping[tuple[str, str], tuple[str, str]] | None = None,
        all_tenant_pages: Mapping[tuple[str, str], PageRecord] | None = None,
        known_kinds: Mapping[tuple[str, str], ResolvedKind] | None = None,
        unfinished_pages: Collection[tuple[str, str]] = (),
        built_kbs: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """
        Matches selected pages into `ConceptGroup`s, filters via `PromotionPolicy.decide_okf`,
        synthesizes cited `ConceptRecord`s (regenerating ONLY concepts citing a changed/newly-selected
        page or queued ACL split), and saves both concepts and cross-space conflicts.

        Pages the rules could not classify are sorted by the LLM once. `known_kinds` brings back
        earlier answers, and new ones are returned as `resolved_kinds` for the caller to store.

        `open_pages` in the result names pages whose work is unfinished, because a call failed or the
        budget ran out. The caller passes them back as `unfinished_pages` in the next build.
        """
        # 1. Always apply ACL changes and source deletions FIRST with 0 LLM calls!
        await self.reconcile_concept_sources_and_acls(tenant_id, current_pages=all_tenant_pages, built_kbs=built_kbs)

        page_list = list(pages)
        if not page_list:
            return {"concepts_written": 0, "concepts_skipped_unchanged": 0, "conflicts_found": 0}

        existing_list = await self._written_here(tenant_id)
        existing_by_id: dict[str, ConceptRecord] = {c.concept_id: c for c in existing_list}

        kinds: dict[tuple[str, str], ResolvedKind] = dict(known_kinds or {})
        score_list = list(scores.values()) if isinstance(scores, Mapping) else list(scores)
        by_page = {(s.kb_id, s.page_id): s for s in score_list}
        unclear = [
            p
            for p in page_list
            if (sc := by_page.get((p.kb_id, p.page_id))) is not None
            and sc.kind == PageKind.OTHER
            and not sc.duplicate_of
            and (p.kb_id, p.page_id) not in kinds
        ]
        self.progress[tenant_id] = f"sorting {len(unclear)} pages that the rules could not"
        new_kinds = await run_blocking(
            resolve_unclear_kinds, unclear, texts, self.llm_extractor, budget
        )
        kinds.update(new_kinds)
        newly_eligible = {k for k, r in new_kinds.items() if r.kind != PageKind.OTHER}
        scores = [
            sc.model_copy(update={"kind": kinds[(sc.kb_id, sc.page_id)].kind})
            if sc.kind == PageKind.OTHER and (sc.kb_id, sc.page_id) in kinds
            else sc
            for sc in score_list
        ]
        # Group under the term the page explains, not under a title like "Notes for newcomers"
        named_pages = [
            p.model_copy(update={"title": kinds[(p.kb_id, p.page_id)].term})
            if (p.kb_id, p.page_id) in kinds and kinds[(p.kb_id, p.page_id)].term
            else p
            for p in page_list
        ]

        # Determine which selected pages actually changed version or content_sha256 since the last build
        changed_page_keys: set[tuple[str, str]] | None = None
        queued_for_tenant = set(self.queued_splits.get(tenant_id, set()))
        for ex_c in existing_list:
            if ex_c.status != "deprecated" and _needs_rebuild(ex_c):
                queued_for_tenant.add(ex_c.concept_id)

        if prior_page_signatures is not None and (existing_list or prior_page_signatures):
            changed_keys: set[tuple[str, str]] = set(newly_eligible) | (
                set(unfinished_pages) & {(p.kb_id, p.page_id) for p in page_list}
            )
            for p in page_list:
                key = (p.kb_id, p.page_id)
                prev_sig = prior_page_signatures.get(key)
                if prev_sig is None or prev_sig != (p.version, p.content_sha256):
                    changed_keys.add(key)
            for split_cid in queued_for_tenant:
                ex_split = existing_by_id.get(split_cid)
                if ex_split is not None:
                    for s in ex_split.sources:
                        changed_keys.add((s.kb_id, s.page_id))
            if not changed_keys:
                # Zero selected pages changed and zero splits queued -> 0 LLM calls!
                return {
                    "concepts_written": 0,
                    "concepts_skipped_unchanged": len(existing_list),
                    "conflicts_found": 0,
                    "resolved_kinds": new_kinds,
                }
            changed_page_keys = changed_keys

        # Identify queued-split old concept rows so once their split replacements are written, the hidden stub is removed
        split_stubs_to_delete: list[str] = list(queued_for_tenant)

        watch = CallWatch(self.llm_extractor, budget)

        def _write_one(
            grp: ConceptGroup, grp_pages: list[PageRecord]
        ) -> tuple[ConceptRecord | None, bool, dict[tuple[str, str], str]]:
            """One concept with a watch of its own, so that concepts written at the same time do not mix up their misses."""
            own = CallWatch(self.llm_extractor, budget)
            writer = copy.copy(self.writer)
            if writer.llm_extractor is not None:
                writer.llm_extractor = own.llm_for(writer.llm_extractor)
            before = own.mark()
            rec = writer.write(grp, page_list, texts, own.budget)
            own.note(before, [(p.kb_id, p.page_id) for p in grp_pages])
            return rec, own.mark() == before, own.open_pages

        current_ids: set[str] = set()
        home_of_page: dict[tuple[str, str], str] = {}

        loop = asyncio.get_running_loop()

        def _save(work: Coroutine[Any, Any, Any]) -> None:
            """From the writing thread. An LLM may write for hours, and a crash must not cost that work."""
            asyncio.run_coroutine_threadsafe(work, loop).result()

        def _match_and_write() -> tuple[list[ConceptRecord], list[ConceptConflict], int]:
            self.progress[tenant_id] = f"comparing {len(named_pages)} pages"
            groups, conflicts = match_concepts(
                named_pages,
                scores,
                texts,
                embedding_provider=self.embedding_provider,
                llm_extractor=self.llm_extractor,
                budget=budget,
                changed_page_keys=changed_page_keys,
                watch=watch,
            )
            pages_by_key = {f"{p.kb_id}::{p.page_id}": p for p in page_list}
            pages_by_bare = {p.page_id: p for p in page_list}
            for g in groups:
                current_ids.add(g.concept_id)
                for tok in g.page_ids:
                    if (hit := pages_by_key.get(tok) or pages_by_bare.get(tok)) is not None:
                        home_of_page[(hit.kb_id, hit.page_id)] = g.concept_id

            written: list[ConceptRecord] = []
            saved = skipped_unchanged = 0
            standing = {c.concept_id for c in existing_list if c.status != "deprecated"}

            def flush() -> None:
                """
                Concepts, and each conflict once all of its sides are stored. Until then no reader can see
                two sides, and a crash leaves no conflict about a concept that does not exist.
                """
                nonlocal saved
                if len(written) > saved:
                    _save(self.vector_store.save_concepts(written[saved:]))
                    standing.update(c.concept_id for c in written[saved:])
                    saved = len(written)
                ready = [c for c in conflicts if set(c.concept_ids) <= standing - unwritten and c.conflict_id not in told]
                if ready:
                    _save(self._save_conflicts(tenant_id, ready))
                    told.update(c.conflict_id for c in ready)

            told: set[str] = set()
            # Concepts whose text this build still has to renew: a new quote may not be in their old text
            unwritten = {
                g.concept_id for g in groups
                if changed_page_keys is None or any(k in changed_page_keys for t in g.page_ids if (p := pages_by_key.get(t) or pages_by_bare.get(t)) for k in [(p.kb_id, p.page_id)])
            }

            def finish(
                grp: ConceptGroup,
                prior: ConceptRecord | None,
                result: tuple[ConceptRecord | None, bool, dict[tuple[str, str], str]],
            ) -> None:
                new_rec, complete, open_pages = result
                for key, why in open_pages.items():
                    if why == NO_ANSWER or key not in watch.open_pages:
                        watch.open_pages[key] = why
                if not complete:
                    return  # half a concept must not replace a whole one
                if new_rec is None or (prior is None and not new_rec.sections):
                    return

                new_rec.data_refs = table_mentions(
                    "\n".join(
                        texts.get(f"{p.kb_id}::{p.page_id}", texts.get(p.page_id, ""))
                        for tok in grp.page_ids
                        if (p := pages_by_key.get(tok) or pages_by_bare.get(tok)) is not None and p.order_reliable
                    )
                )
                if prior is not None:
                    # Task 16 meaning-preservation check: if normalized claims did not change,
                    # preserve `generated_at`, `status`, and `verified` reviews!
                    if new_rec.compute_meaning_sha256() == prior.compute_meaning_sha256():
                        new_rec.generated_at = prior.generated_at
                        new_rec.verified = list(prior.verified)
                        new_rec.status = prior.status
                    else:
                        # Advance `generated_at` strictly past prior timestamps while retaining review history
                        new_rec.generated_at = self._next_generated_at(prior)
                        new_rec.verified = list(prior.verified)
                        new_rec.status = "draft"

                written.append(new_rec)
                unwritten.discard(new_rec.concept_id)
                if len(written) - saved >= self.save_every:
                    flush()

            for n, grp in enumerate(groups, start=1):
                self.progress[tenant_id] = f"writing concepts, {n} of {len(groups)}"
                if len(written) - saved >= self.save_every:
                    flush()
                dec = self.promotion_policy.decide_okf(grp, grp.domain_path)
                if not dec.allow:
                    continue

                grp_pages: list[PageRecord] = []
                for tok in grp.page_ids:
                    p_hit = pages_by_key.get(tok) or pages_by_bare.get(tok)
                    if p_hit is not None and p_hit.order_reliable:
                        grp_pages.append(p_hit)
                if not grp_pages:
                    continue

                cur_sig = sorted(
                    (p.kb_id, p.page_id, p.version, p.content_sha256, tuple(p.acl_groups))
                    for p in grp_pages
                )
                prior = existing_by_id.get(grp.concept_id)
                if prior is not None and built_kbs is not None and any(s.kb_id not in built_kbs for s in prior.sources):
                    # Written from pages that this build did not read. Writing it again would lose their claims.
                    skipped_unchanged += 1
                    continue
                if prior is not None and not _needs_rebuild(prior):
                    prior_sig = sorted(
                        (s.kb_id, s.page_id, s.version, s.content_sha256, tuple(s.acl_groups))
                        for s in prior.sources
                    )
                    if cur_sig == prior_sig:
                        skipped_unchanged += 1
                        unwritten.discard(grp.concept_id)
                        merged_cids = sorted(set(prior.conflict_ids) | set(grp.conflicts))
                        if merged_cids != sorted(prior.conflict_ids):
                            updated_prior = prior.model_copy(
                                deep=True, update={"conflict_ids": merged_cids}
                            )
                            written.append(updated_prior)
                        continue
                    if changed_page_keys is not None and not any(
                        (p.kb_id, p.page_id) in changed_page_keys for p in grp_pages
                    ):
                        skipped_unchanged += 1
                        continue
                elif (
                    prior is None
                    and changed_page_keys is not None
                    and not any((p.kb_id, p.page_id) in changed_page_keys for p in grp_pages)
                ):
                    skipped_unchanged += 1
                    continue

                if pool is None:
                    finish(grp, prior, _write_one(grp, grp_pages))
                    continue
                # Results are taken in the order of the groups, so what is stored does not depend on timing
                running.append((grp, prior, pool.submit(_write_one, grp, grp_pages)))
                if len(running) >= 2 * self.llm_concurrency:
                    g0, p0, fut = running.popleft()
                    finish(g0, p0, fut.result())

            while running:
                g0, p0, fut = running.popleft()
                finish(g0, p0, fut.result())
            flush()
            return written, conflicts, skipped_unchanged

        live = bool(getattr(self.llm_extractor, "use_live_llm", False))
        pool = ThreadPoolExecutor(self.llm_concurrency, "concepts") if live and self.llm_concurrency > 1 else None
        running: deque[tuple[ConceptGroup, ConceptRecord | None, Future[Any]]] = deque()
        try:
            written_concepts, detected_conflicts, skipped_cnt = await run_blocking(_match_and_write)
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        written_ids = {c.concept_id for c in written_concepts}
        if written_concepts:
            await self.vector_store.save_concepts(written_concepts)
            covered_pages = {(s.kb_id, s.page_id) for c in written_concepts for s in c.sources}
            for stub_cid in split_stubs_to_delete:
                if stub_cid not in written_ids:
                    stub = existing_by_id.get(stub_cid)
                    if stub is not None and not {
                        (s.kb_id, s.page_id) for s in stub.sources
                    } <= covered_pages:
                        continue  # not replaced yet: keep it hidden and queued
                    await self.vector_store.delete_concept(tenant_id, stub_cid)
                self.queued_splits.get(tenant_id, set()).discard(stub_cid)
        await self._retire_absorbed(tenant_id, existing_list, current_ids, home_of_page)
        return {
            "concepts_written": len(written_concepts),
            "concepts_skipped_unchanged": skipped_cnt,
            "conflicts_found": len(detected_conflicts),
            "resolved_kinds": new_kinds,
            "open_pages": watch.open_pages,
        }

    async def list_concepts(
        self,
        tenant_id: str = "enterprise_default",
        *,
        domain_prefix: str | None = None,
        status: str | None = None,
        include_drafts: bool = True,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[ConceptRecord]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        statuses: list[str] | None = None
        if status:
            statuses = [status.strip().lower()]
        elif not include_drafts:
            statuses = ["stable"]
        dom_filter = [normalize_domain_path(domain_prefix)] if domain_prefix else None
        return await self._without_hidden_references(
            safe_tenant,
            await self.vector_store.list_concepts(
                safe_tenant,
                caller_acl_groups=safe_acls,
                domain_filter=dom_filter,
                statuses=statuses,
                include_shared=include_shared,
            ),
            safe_acls,
        )

    async def _without_hidden_references(
        self, tenant_id: str, concepts: Sequence[ConceptRecord], acls: list[str] | None
    ) -> list[ConceptRecord]:
        """Removes links to concepts and conflicts the caller may not know about."""
        if acls is None:
            return list(concepts)
        refs = {
            ref
            for c in concepts
            for ref in (*c.variant_concept_ids, *([c.superseded_by] if c.superseded_by else []))
        }
        shown_conflicts: set[str] = set()
        if any(c.conflict_ids for c in concepts):
            confs = await self.vector_store.list_concept_conflicts(
                tenant_id, concept_ids=[c.concept_id for c in concepts]
            )
            refs |= {cid for conf in confs for cid in conf.concept_ids}
        visible = {c.concept_id for c in concepts}
        for ref in sorted(refs - visible):
            if await self.vector_store.get_concept(tenant_id, ref, caller_acl_groups=acls):
                visible.add(ref)
        if any(c.conflict_ids for c in concepts):
            shown_conflicts = {conf.conflict_id for conf in confs if set(conf.concept_ids) <= visible}
        return [
            c.model_copy(
                update={
                    "variant_concept_ids": [v for v in c.variant_concept_ids if v in visible],
                    "superseded_by": c.superseded_by if c.superseded_by in visible else None,
                    "conflict_ids": [i for i in c.conflict_ids if i in shown_conflicts],
                }
            )
            for c in concepts
        ]

    async def get_concept(
        self,
        tenant_id: str,
        concept_id: str,
        *,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> ConceptRecord | None:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        clean_id = concept_id.strip().lstrip("/")
        rec = await self.vector_store.get_concept(
            safe_tenant,
            clean_id,
            caller_acl_groups=safe_acls,
            include_shared=include_shared,
        )
        if rec is None:
            return None
        return (await self._without_hidden_references(safe_tenant, [rec], safe_acls))[0]

    async def search_concepts(
        self,
        tenant_id: str,
        query: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        top_k: int = 5,
        include_drafts: bool = False,
        now: datetime | str | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        from ..concept_retrieval import search_concepts as _search_concepts

        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id,
            list(caller_acl_groups) if caller_acl_groups is not None else None,
            required_role="reader",
        )
        return await _search_concepts(
            safe_tenant,
            query,
            caller_acl_groups=safe_acls,
            domain_filter=domain_filter,
            top_k=top_k,
            include_drafts=include_drafts,
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
            now=now,
            include_shared=include_shared,
        )

    async def review_concept(
        self,
        tenant_id: str,
        concept_id: str,
        action: Literal["approve", "reject", "edit"],
        note: str = "",
        edited_sections: Sequence[ConceptSection | dict[str, Any]] | None = None,
    ) -> ConceptRecord:
        """
        Domain-steward review workflow (Task 15):
          - Reviewer MUST come from signed-in `AuthPrincipal`, never from request body.
          - Requires human principal with `"steward" in principal.roles` directly (admin alone is 403),
            matching `steward_domains`, and ACL visibility over EVERY source of the concept.
          - Refuses missing source visibility with a uniform 403 message so hidden sources never leak.
          - Records steward, domain, time, note, and concept version in the governance audit trail.
        """
        principal = get_current_principal()
        if principal is None:
            raise PermissionError(_DENIED_MSG)
        safe_tenant = self.security.enforcer.enforce_tenant(principal, tenant_id)
        if not principal.is_human_principal or "steward" not in principal.roles:
            raise PermissionError(_DENIED_MSG)
        if not principal.steward_domains:
            raise PermissionError(_DENIED_MSG)

        clean_id = concept_id.strip().lstrip("/")
        # Load unfiltered internally, then answer missing, hidden and foreign concepts identically
        concept = await self.vector_store.get_concept(
            safe_tenant, clean_id, caller_acl_groups=None, include_shared=False
        )
        if concept is None:
            raise PermissionError(_DENIED_MSG)

        if not principal_is_domain_steward(principal, concept.domain_path):
            raise PermissionError(_DENIED_MSG)
        if not self._steward_can_see_all_sources(concept, principal):
            raise PermissionError(_DENIED_MSG)

        act = action.strip().lower()
        if act not in {"approve", "reject", "edit"}:
            raise ValueError(f"Invalid review action '{action}'. Expected 'approve', 'reject', or 'edit'.")

        now_dt = datetime.now(timezone.utc)
        gen_dt = _parse_utc(concept.generated_at)
        prior_ver_dts = [dt for dt in (_parse_utc(v.at) for v in concept.verified) if dt is not None]
        max_existing_dt = max([dt for dt in ([gen_dt] + prior_ver_dts) if dt is not None], default=None)

        updated = concept.model_copy(deep=True)
        actor_id = f"human:{principal.subject}"

        if act == "approve":
            blockers = [
                r
                for r in (REWRITE_QUEUED, "acl_split_queued", "runbook_steps_missing")
                if r in concept.draft_reason
            ]
            if concept.kind == PageKind.RUNBOOK and "source_truncated" in concept.draft_reason:
                blockers.append("source_truncated")
            if blockers:
                raise ValueError(
                    f"This concept is incomplete and cannot be approved yet: {concept.draft_reason}. "
                    "Rebuild it, or edit it so that nothing is missing."
                )
            if max_existing_dt is not None and now_dt < max_existing_dt:
                now_dt = max_existing_dt
            stamp_iso = _format_utc(now_dt)
            updated.status = "stable"
            updated.draft_reason = ""
            updated.verified.append(VerificationEvent(by=actor_id, at=stamp_iso))
        elif act == "reject":
            if max_existing_dt is not None and now_dt <= max_existing_dt:
                now_dt = max_existing_dt + timedelta(milliseconds=1)
            stamp_iso = _format_utc(now_dt)
            updated.status = "deprecated"
            updated.generated_at = stamp_iso
        else:  # "edit"
            if edited_sections is not None:
                parsed_secs, bodies = await self._validated_edit(
                    concept,
                    [
                        s if isinstance(s, ConceptSection) else ConceptSection.model_validate(s)
                        for s in edited_sections
                    ],
                )
                updated.sections = parsed_secs
                if not _needs_rebuild(concept):
                    updated.draft_reason = self._draft_reason_after_edit(concept, parsed_secs, bodies)
                if parsed_secs and parsed_secs[0].claims:
                    updated.description = parsed_secs[0].claims[0].text
            if max_existing_dt is not None and now_dt <= max_existing_dt:
                now_dt = max_existing_dt + timedelta(milliseconds=1)
            stamp_iso = _format_utc(now_dt)
            # Advancing generated_at past all prior verified[].at drops OKF §5.3 trust tier until re-approved
            updated.generated_at = stamp_iso
            updated.status = "draft"

        updated.content_sha256 = updated.compute_meaning_sha256()
        await self.vector_store.save_concepts([updated])

        await self.vector_store.append_concept_audit(
            OntologyAuditEntry(
                entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                tenant_id=safe_tenant,
                action=f"CONCEPT_{act.upper()}",
                concept_kind="OKF_CONCEPT",
                concept_name=updated.concept_id,
                actor=actor_id,
                reason=(
                    f"domain={updated.domain_path}; version={updated.content_sha256[:12]}; "
                    f"note={note.strip()}"
                ),
                created_at=stamp_iso,
            )
        )
        return updated

    async def _source_bodies(self, concept: ConceptRecord) -> dict[str, str]:
        """Current text of each source page of `concept`, by `source_id`. Missing pages are left out."""
        regs = {
            kb.kb_id: kb
            for kb in await self.vector_store.list_registered_kbs(tenant_id=concept.tenant_id)
        }
        wanted = {(s.kb_id, s.page_id): s.source_id for s in concept.sources}
        bodies: dict[str, str] = {}
        for kb_id in sorted({kid for kid, _ in wanted if kid in regs}):
            chunks = await self.vector_store.fetch_kb_chunks(
                kb_id,
                only_unindexed_or_changed=False,
                tenant_id=concept.tenant_id,
                resolve_reference_text=True,
            )
            by_id = {c.chunk_id: c for c in chunks}
            for page in assemble_pages(chunks, {kb_id: regs[kb_id]})[0]:
                sid = wanted.get((page.kb_id, page.page_id))
                if sid is not None:
                    bodies[sid] = page_text(page, by_id)
        return bodies

    async def _validated_edit(
        self, concept: ConceptRecord, sections: Sequence[ConceptSection]
    ) -> tuple[list[ConceptSection], dict[str, str]]:
        """
        Holds a steward's edit to the same rule as LLM claims: every claim names a source of this
        concept, quotes it exactly, and does not negate its own quote.
        """
        if not any(sec.claims for sec in sections):
            raise ValueError("An edit needs at least one claim. Use 'reject' to withdraw a concept.")
        known_quotes: dict[str, list[str]] = {s.source_id: [] for s in concept.sources}
        for sec in concept.sections:
            for clm in sec.claims:
                known_quotes.setdefault(clm.source_id, []).append(clm.quote)
        bodies = await self._source_bodies(concept)
        checked: list[ConceptSection] = []
        for sec in sections:
            claims: list[ConceptClaim] = []
            for clm in sec.claims:
                text, quote = clm.text.strip(), clm.quote.strip()
                if clm.source_id not in {s.source_id for s in concept.sources}:
                    raise ValueError(f"Unknown source_id '{clm.source_id}' for this concept.")
                if not text or not quote:
                    raise ValueError("Every claim needs text and an exact quote from its source.")
                verbatim = ""
                for body in [bodies.get(clm.source_id, ""), *known_quotes[clm.source_id]]:
                    span = _locate_verbatim_or_ws_normalized(quote, body) if body else None
                    if span is not None:
                        verbatim = body[span[0] : span[1]]
                        break
                if not verbatim:
                    raise ValueError(f"Quote not found in source '{clm.source_id}': {quote[:120]}")
                if _has_polarity_flip(text, verbatim):
                    raise ValueError(
                        f"Claim and quote disagree on a negation (such as 'not'): {text[:120]}"
                    )
                claims.append(
                    ConceptClaim(text=text, source_id=clm.source_id, quote=verbatim)
                )
            if claims:
                checked.append(
                    ConceptSection(heading=sec.heading, claims=claims, ordered=sec.ordered)
                )
        return checked, bodies

    @staticmethod
    def _draft_reason_after_edit(
        concept: ConceptRecord, sections: Sequence[ConceptSection], bodies: Mapping[str, str]
    ) -> str:
        """A steward's edit settles earlier warnings, except runbook steps that are still missing."""
        if concept.kind != PageKind.RUNBOOK:
            return ""
        if any(s.source_id not in bodies for s in concept.sources):
            return concept.draft_reason  # cannot recount without the pages
        missing, total = missing_runbook_steps(sections, bodies)
        return f"runbook_steps_missing({missing}/{total})" if missing else ""

    async def list_conflicts(
        self,
        tenant_id: str = "enterprise_default",
        *,
        status: str | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[ConceptConflict]:
        """
        Lists cross-concept conflicts visible to the caller.
        Security invariant: a conflict is returned ONLY when the caller can see EVERY concept in it.
        """
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        visible_concepts = await self.vector_store.list_concepts(
            safe_tenant,
            caller_acl_groups=safe_acls,
            include_shared=include_shared,
        )
        visible_cids = {c.concept_id for c in visible_concepts}
        raw_conflicts = await self.vector_store.list_concept_conflicts(
            safe_tenant, status=status, include_shared=include_shared
        )
        return [
            conf
            for conf in raw_conflicts
            if conf.concept_ids and all(cid in visible_cids for cid in conf.concept_ids)
        ]

    async def resolve_conflict(
        self,
        tenant_id: str,
        conflict_id: str,
        *,
        action: Literal["resolve", "accept"] = "resolve",
        note: str = "",
    ) -> ConceptConflict:
        """
        Resolves or accepts a cross-domain `ConceptConflict`.
        Requires agreement from a domain steward of EACH involved concept's domain (one person
        holding both domains in `steward_domains` satisfies both). Stays `open` after only one side agrees.
        """
        principal = get_current_principal()
        if principal is None:
            raise PermissionError(_DENIED_MSG)
        safe_tenant = self.security.enforcer.enforce_tenant(principal, tenant_id)
        if not principal.is_human_principal or "steward" not in principal.roles:
            raise PermissionError(_DENIED_MSG)
        if not principal.steward_domains:
            raise PermissionError(_DENIED_MSG)

        act = action.strip().lower()
        if act not in {"resolve", "accept"}:
            raise ValueError(f"Invalid conflict action '{action}'. Expected 'resolve' or 'accept'.")

        conf = await self.vector_store.get_concept_conflict(
            safe_tenant, conflict_id.strip(), include_shared=False
        )
        if conf is None:
            raise PermissionError(_DENIED_MSG)

        involved_concepts: list[ConceptRecord] = []
        for cid in conf.concept_ids:
            c_rec = await self.vector_store.get_concept(
                safe_tenant, cid, caller_acl_groups=None, include_shared=False
            )
            if c_rec is not None:
                involved_concepts.append(c_rec)
        if not involved_concepts:
            raise PermissionError(_DENIED_MSG)

        required_domains = sorted({c.domain_path for c in involved_concepts})
        covered_now: list[str] = []
        for c_rec in involved_concepts:
            if principal_is_domain_steward(principal, c_rec.domain_path):
                if not self._steward_can_see_all_sources(c_rec, principal):
                    raise PermissionError(_DENIED_MSG)
                if c_rec.domain_path not in covered_now:
                    covered_now.append(c_rec.domain_path)

        if not covered_now:
            raise PermissionError(_DENIED_MSG)

        now_iso = utc_now_iso()
        actor_id = f"human:{principal.subject}"
        updated_conf = conf.model_copy(deep=True)
        for d in covered_now:
            if d not in updated_conf.agreed_domains:
                updated_conf.agreed_domains.append(d)
        updated_conf.agreed_domains.sort()
        updated_conf.resolution_notes.append(
            {
                "by": actor_id,
                "domains": ",".join(covered_now),
                "action": act,
                "note": note.strip(),
                "at": now_iso,
            }
        )
        if all(req_d in set(updated_conf.agreed_domains) for req_d in required_domains):
            updated_conf.status = "resolved" if act == "resolve" else "accepted"
        else:
            updated_conf.status = "open"
        updated_conf.updated_at = now_iso

        await self.vector_store.save_concept_conflicts([updated_conf])

        await self.vector_store.append_concept_audit(
            OntologyAuditEntry(
                entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                tenant_id=safe_tenant,
                action=f"CONFLICT_{act.upper()}",
                concept_kind="OKF_CONFLICT",
                concept_name=updated_conf.conflict_id,
                actor=actor_id,
                reason=(
                    f"domains={','.join(covered_now)}; status={updated_conf.status}; "
                    f"concepts={','.join(updated_conf.concept_ids)}; note={note.strip()}"
                ),
                created_at=now_iso,
            )
        )
        return updated_conf
