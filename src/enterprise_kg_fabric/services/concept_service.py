"""
OKF Concept orchestration, domain-steward review, and dual-steward conflict resolution (Tasks 15–16).
"""
from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from ..adapters.pgvector_store import PgVectorStorePort
from ..auth import AuthPrincipal, get_current_principal, principal_is_domain_steward
from ..concept_matcher import match_concepts
from ..concept_models import (
    ConceptConflict,
    ConceptRecord,
    ConceptSection,
    VerificationEvent,
)
from ..concept_writer import ConceptWriter
from ..llm_budget import LLMBudget
from ..models import OntologyAuditEntry, normalize_domain_path, utc_now_iso
from ..okf_bundles import _is_acl_visible
from ..page_assembler import PageRecord
from ..page_scorer import PageScore
from ..promotion_policy import PromotionPolicy
from ..vector_clustering import EmbeddingProvider, run_blocking
from .contracts import OntologyGovernanceContract, ServiceSecurityGuard

_DENIED_MSG = "Forbidden: insufficient domain steward permissions for this concept."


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
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.governance = governance
        self.security = security or ServiceSecurityGuard()
        self.llm_extractor = llm_extractor
        self.promotion_policy = promotion_policy or PromotionPolicy.load()
        self.writer = concept_writer or ConceptWriter(llm_extractor=llm_extractor)

    @staticmethod
    def _steward_can_see_all_sources(concept: ConceptRecord, principal: AuthPrincipal) -> bool:
        caller_acls = list(principal.acl_groups or [])
        if not _is_acl_visible(concept.acl_groups, caller_acls):
            return False
        for src in concept.sources:
            if not _is_acl_visible(src.acl_groups, caller_acls):
                return False
        return True

    async def build_concepts_from_pages(
        self,
        tenant_id: str,
        pages: Sequence[PageRecord],
        scores: Sequence[PageScore] | Mapping[str, PageScore],
        texts: Mapping[str, str],
        budget: LLMBudget | None = None,
    ) -> dict[str, Any]:
        """
        Matches selected pages into `ConceptGroup`s, filters via `PromotionPolicy.decide_okf`,
        synthesizes cited `ConceptRecord`s (skipping unchanged existing concepts), and saves
        both concepts and cross-space conflicts.
        """
        page_list = list(pages)
        if not page_list:
            return {"concepts_written": 0, "concepts_skipped_unchanged": 0, "conflicts_found": 0}

        existing_list = await self.vector_store.list_concepts(
            tenant_id, caller_acl_groups=None, include_shared=False
        )
        existing_by_id: dict[str, ConceptRecord] = {c.concept_id: c for c in existing_list}

        def _match_and_write() -> tuple[list[ConceptRecord], list[ConceptConflict], int]:
            groups, conflicts = match_concepts(
                page_list,
                scores,
                texts,
                embedding_provider=self.embedding_provider,
                llm_extractor=self.llm_extractor,
                budget=budget,
            )
            pages_by_key = {f"{p.kb_id}::{p.page_id}": p for p in page_list}
            pages_by_bare = {p.page_id: p for p in page_list}

            written: list[ConceptRecord] = []
            skipped_unchanged = 0

            for grp in groups:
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
                if prior is not None:
                    prior_sig = sorted(
                        (s.kb_id, s.page_id, s.version, s.content_sha256, tuple(s.acl_groups))
                        for s in prior.sources
                    )
                    if cur_sig == prior_sig:
                        skipped_unchanged += 1
                        # Still attach any newly detected conflict IDs without making an LLM call
                        merged_cids = sorted(set(prior.conflict_ids) | set(grp.conflicts))
                        if merged_cids != sorted(prior.conflict_ids):
                            updated_prior = prior.model_copy(
                                deep=True, update={"conflict_ids": merged_cids}
                            )
                            written.append(updated_prior)
                        continue

                new_rec = self.writer.write(grp, page_list, texts, budget)
                if new_rec is None:
                    continue

                if prior is not None:
                    # Task 16 meaning-preservation check: if normalized claims did not change,
                    # preserve `generated_at`, `status`, and `verified` reviews!
                    if new_rec.compute_meaning_sha256() == prior.compute_meaning_sha256():
                        new_rec.generated_at = prior.generated_at
                        new_rec.verified = list(prior.verified)
                        new_rec.status = prior.status
                    else:
                        # Advance `generated_at` strictly past prior timestamps while retaining review history
                        now_dt = datetime.now(timezone.utc)
                        prior_dts = [
                            dt
                            for dt in (
                                [_parse_utc(prior.generated_at)]
                                + [_parse_utc(v.at) for v in prior.verified]
                            )
                            if dt is not None
                        ]
                        if prior_dts and now_dt <= max(prior_dts):
                            now_dt = max(prior_dts) + timedelta(milliseconds=1)
                        new_rec.generated_at = _format_utc(now_dt)
                        new_rec.verified = list(prior.verified)
                        new_rec.status = "draft"

                written.append(new_rec)

            return written, conflicts, skipped_unchanged

        written_concepts, detected_conflicts, skipped_cnt = await run_blocking(_match_and_write)
        if written_concepts:
            await self.vector_store.save_concepts(written_concepts)
        if detected_conflicts:
            # Preserve existing resolution status when conflict pair was already resolved/accepted
            existing_confs = {
                c.conflict_id: c
                for c in await self.vector_store.list_concept_conflicts(
                    tenant_id, include_shared=False
                )
            }
            merged_confs: list[ConceptConflict] = []
            for conf in detected_conflicts:
                prev_c = existing_confs.get(conf.conflict_id)
                if prev_c is not None and prev_c.status in {"resolved", "accepted"}:
                    merged_confs.append(prev_c)
                else:
                    merged_confs.append(conf)
            await self.vector_store.save_concept_conflicts(merged_confs)

        return {
            "concepts_written": len(written_concepts),
            "concepts_skipped_unchanged": skipped_cnt,
            "conflicts_found": len(detected_conflicts),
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
        return await self.vector_store.list_concepts(
            safe_tenant,
            caller_acl_groups=safe_acls,
            domain_filter=dom_filter,
            statuses=statuses,
            include_shared=include_shared,
        )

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
        return await self.vector_store.get_concept(
            safe_tenant,
            clean_id,
            caller_acl_groups=safe_acls,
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
        # Load unfiltered internally, then run uniform steward + source-visibility check so 403 vs 404
        # never reveals the existence of hidden sources!
        concept = await self.vector_store.get_concept(
            safe_tenant, clean_id, caller_acl_groups=None, include_shared=False
        )
        if concept is None:
            raise KeyError(f"Concept '{clean_id}' not found for tenant '{safe_tenant}'.")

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
                parsed_secs = [
                    s if isinstance(s, ConceptSection) else ConceptSection.model_validate(s)
                    for s in edited_sections
                ]
                updated.sections = parsed_secs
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

        tbox = await self.governance.load_or_get_tbox(safe_tenant)
        tbox.audit_trail.append(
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
                tbox_version=tbox.version,
                created_at=stamp_iso,
            )
        )
        await self.governance.save_and_publish_tbox(tbox)
        return updated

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
            raise KeyError(f"Concept conflict '{conflict_id}' not found for tenant '{safe_tenant}'.")

        involved_concepts: list[ConceptRecord] = []
        for cid in conf.concept_ids:
            c_rec = await self.vector_store.get_concept(
                safe_tenant, cid, caller_acl_groups=None, include_shared=False
            )
            if c_rec is not None:
                involved_concepts.append(c_rec)
        if not involved_concepts:
            raise KeyError(f"Concepts for conflict '{conflict_id}' no longer exist.")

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

        tbox = await self.governance.load_or_get_tbox(safe_tenant)
        tbox.audit_trail.append(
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
                tbox_version=tbox.version,
                created_at=now_iso,
            )
        )
        await self.governance.save_and_publish_tbox(tbox)
        return updated_conf
