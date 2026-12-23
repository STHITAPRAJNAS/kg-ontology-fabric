"""Regression tests for independent Review 3 (C1-C7): permissions, unchecked text, long runbooks, reviews."""
from __future__ import annotations

import json
import re

import httpx
import pytest

from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import (
    AuthConfig,
    AuthMode,
    AuthPrincipal,
    create_hs256_jwt,
    reset_current_principal,
    set_current_principal,
)
from enterprise_kg_fabric.concept_models import (
    ConceptClaim,
    ConceptConflict,
    ConceptGroup,
    ConceptRecord,
    ConceptSection,
    ConceptSource,
    VerificationEvent,
)
from enterprise_kg_fabric.concept_retrieval import compute_concept_trust
from enterprise_kg_fabric.concept_writer import ConceptWriter
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

SECRET = "Project Falcon reversals are booked off-ledger."
OPEN = "Volume is reported daily."
CID = "finance/payments/metric/settled-volume"
RID = "finance/risk/metric/settled-volume"


def _page(pid: str, acl: list[str], sha: str | None = None) -> PageRecord:
    return PageRecord(
        tenant_id="t", kb_id="k", page_id=pid, doc_id=pid, domain_path="finance/payments",
        title="Settled Volume", chunk_ids=["c"], content_sha256=sha or f"h{pid}", acl_groups=acl,
        order_reliable=True,
    )  # fmt: skip


def _src(sid: str, pid: str, acl: list[str]) -> ConceptSource:
    return ConceptSource(source_id=sid, kb_id="k", page_id=pid, title=pid, content_sha256=f"h{pid}", acl_groups=acl)


def _claim(text: str, sid: str) -> ConceptClaim:
    return ConceptClaim(text=text, source_id=sid, quote=text)


def _concept() -> ConceptRecord:
    return ConceptRecord(
        concept_id=CID, tenant_id="t", domain_path="finance/payments", kind=PageKind.METRIC,
        title="Settled Volume", description=SECRET,
        sections=[ConceptSection(heading="Falcon off-ledger rule", claims=[_claim(SECRET, "s1"), _claim(OPEN, "s2")])],
        sources=[_src("s1", "p1", ["exec"]), _src("s2", "p2", ["public"])],
        acl_groups=["exec"], status="stable", generated_at="2026-12-20T00:00:00Z",
        verified=[VerificationEvent(by="human:ann", at="2026-12-21T00:00:00Z")], conflict_ids=["cf"],
    )  # fmt: skip


async def _seed() -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    c = _concept()
    other = ConceptRecord(
        concept_id=RID, tenant_id="t", domain_path="finance/risk", kind=PageKind.METRIC, title="Settled Volume",
        description=OPEN, sections=[ConceptSection(heading="Definition", claims=[_claim(OPEN, "s2")])],
        sources=[_src("s2", "p2", ["public"])], conflict_ids=["cf"],
    )  # fmt: skip
    await svc.vector_store.save_concepts([c, other])
    await svc.vector_store.save_concept_conflicts(
        [ConceptConflict(conflict_id="cf", tenant_id="t", concept_ids=[CID, RID], summary=SECRET, quotes={CID: SECRET, RID: OPEN})]
    )
    return svc


class _Writer:
    use_live_llm = True

    def __init__(self, payload) -> None:
        self.payload = payload
        self.write_prompts: list[str] = []

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: object = None) -> str:
        if "<untrusted_claims_json>" in prompt:
            items = json.loads(prompt.split("<untrusted_claims_json>")[1].split("</untrusted_claims_json>")[0])
            return json.dumps({"verdicts": [{"index": i["index"], "verdict": "supports"} for i in items]})
        self.write_prompts.append(prompt)
        return json.dumps(self.payload(prompt))


def _sid(prompt: str) -> str:
    return re.search(r'untrusted_source id="([^"]+)"', prompt).group(1)


# ---------------------------------------------------------------- C1 + C4


@pytest.mark.asyncio
async def test_deleting_a_restricted_source_never_widens_access_or_keeps_its_text() -> None:
    svc = await _seed()
    await svc.concepts.reconcile_concept_sources_and_acls("t", {("k", "p2"): _page("p2", ["public"])})

    # Every read surface, as a public caller
    assert await svc.get_concept("t", CID, caller_acl_groups=["public"]) is None
    hits = await svc.concepts.search_concepts("t", "settled volume", caller_acl_groups=["public"], include_drafts=True)
    assert CID not in json.dumps([str(h) for h in hits])
    assert await svc.concepts.list_conflicts("t", caller_acl_groups=["public"]) == []

    # The stored record, as the people who could always see it
    rec = await svc.get_concept("t", CID, caller_acl_groups=["exec"])
    assert rec is not None
    assert "Falcon" not in rec.model_dump_json()
    assert rec.acl_groups == ["exec"]
    assert rec.status == "draft" and rec.draft_reason == "rewrite_queued"
    assert rec.generated_at > "2026-12-21T00:00:00Z"
    assert compute_concept_trust(rec) != "human-reviewed"
    assert "Falcon" not in str([c.model_dump() for c in await svc.vector_store.list_concept_conflicts("t")])


@pytest.mark.asyncio
async def test_export_and_mcp_do_not_leak_after_restricted_source_is_deleted() -> None:
    svc = await _seed()
    await svc.concepts.reconcile_concept_sources_and_acls("t", {("k", "p2"): _page("p2", ["public"])})
    secret = "regression-jwt-secret-key-at-least-32-bytes!"
    app = create_kg_fabric_app(service=svc, auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=secret))
    tok = create_hs256_jwt(
        {"sub": "bob", "tenant_id": "t", "roles": ["reader"], "acl_groups": ["public"], "exp": 4102444800}, secret
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": f"Bearer {tok}"}
    ) as client:
        for url in ("/v1/ontology/export.okf.json?tenant_id=t", "/v1/concepts?tenant_id=t", "/v1/concept-conflicts?tenant_id=t"):
            resp = await client.get(url)
            assert resp.status_code == 200, resp.text
            assert "Falcon" not in resp.text and CID not in resp.text


@pytest.mark.asyncio
async def test_deleting_the_last_source_leaves_an_empty_tombstone() -> None:
    svc = await _seed()
    await svc.concepts.reconcile_concept_sources_and_acls("t", {})
    rec = await svc.get_concept("t", CID, caller_acl_groups=["exec"])
    assert rec is not None and rec.status == "deprecated" and rec.sections == [] and rec.description == ""
    assert rec.acl_groups == ["exec"]
    assert await svc.get_concept("t", CID, caller_acl_groups=["public"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sha,expected", [("hp1", ["public"]), ("changed", ["exec"])])
async def test_loosened_source_only_opens_a_concept_built_from_that_exact_text(sha: str, expected: list[str]) -> None:
    """The restricted paragraph may have been removed just before the page was opened up."""
    svc = await _seed()
    pages = {("k", "p1"): _page("p1", ["public"], sha), ("k", "p2"): _page("p2", ["public"])}
    await svc.concepts.reconcile_concept_sources_and_acls("t", pages)
    rec = await svc.get_concept("t", CID, caller_acl_groups=["exec", "public"])
    assert rec is not None and rec.acl_groups == expected
    # A second pass must not open it either
    await svc.concepts.reconcile_concept_sources_and_acls("t", pages)
    rec = await svc.get_concept("t", CID, caller_acl_groups=["exec", "public"])
    assert rec is not None and rec.acl_groups == expected


# ---------------------------------------------------------------- C2


def test_unchecked_description_and_heading_are_not_published() -> None:
    body = "Settled volume excludes reversals. It is reported daily."

    def payload(p: str) -> dict:
        return {
            "description": "Settled volume INCLUDES reversals and was approved by the CFO.",
            "sections": [
                {
                    "heading": "Approved by the CFO for external use",
                    "ordered": False,
                    "claims": [{"text": "Settled volume excludes reversals.", "source_id": _sid(p), "quote": "Settled volume excludes reversals."}],
                }
            ],
        }

    grp = ConceptGroup(domain_path="finance/payments", kind=PageKind.METRIC, title="Settled Volume", page_ids=["k::p1"])
    rec = ConceptWriter(llm_extractor=_Writer(payload)).write(grp, [_page("p1", ["public"])], {"k::p1": body}, None)
    assert rec is not None
    assert rec.description == "Settled volume excludes reversals."
    assert "CFO" not in rec.model_dump_json()


# ---------------------------------------------------------------- C3

STEPS = [
    f"{i}. Run the documented command number {i} on the ledger host and wait for the confirmation message before moving on."
    for i in range(1, 61)
]


def _runbook_group() -> ConceptGroup:
    return ConceptGroup(domain_path="finance/payments", kind=PageKind.RUNBOOK, title="Failover", page_ids=["k::p1"])


def test_long_numbered_runbook_keeps_every_step_in_order() -> None:
    body = "# Failover\nWarning: never run this during settlement.\n" + "\n".join(STEPS)
    llm = _Writer(lambda p: {"description": "", "sections": []})
    rec = ConceptWriter(llm_extractor=llm).write(_runbook_group(), [_page("p1", ["public"])], {"k::p1": body}, None)
    assert rec is not None
    steps = [c.text for s in rec.sections if s.ordered for c in s.claims]
    assert len(steps) == 60
    assert [int(re.search(r"number (\d+)", s).group(1)) for s in steps] == list(range(1, 61))
    assert "never run this during settlement" in rec.model_dump_json()
    assert rec.draft_reason == ""


def test_runbook_that_loses_steps_says_so() -> None:
    body = "\n".join(STEPS[:10])

    def payload(p: str) -> dict:
        claims = [{"text": s, "source_id": _sid(p), "quote": s} for s in STEPS[:7]]
        return {"description": "", "sections": [{"heading": "Steps", "ordered": True, "claims": claims}]}

    rec = ConceptWriter(llm_extractor=_Writer(payload)).write(_runbook_group(), [_page("p1", ["public"])], {"k::p1": body}, None)
    assert rec is not None and "runbook_steps_missing(3/10)" in rec.draft_reason


def test_long_page_that_is_not_fully_read_says_so() -> None:
    first = "Settled volume excludes reversals."
    body = first + "\n" + "Background sentence about the ledger. " * 2000

    def payload(p: str) -> dict:
        return {"description": "", "sections": [{"heading": "Definition", "ordered": False, "claims": [{"text": first, "source_id": _sid(p), "quote": first}]}]}

    grp = ConceptGroup(domain_path="finance/payments", kind=PageKind.METRIC, title="Settled Volume", page_ids=["k::p1"])
    rec = ConceptWriter(llm_extractor=_Writer(payload)).write(grp, [_page("p1", ["public"])], {"k::p1": body}, None)
    assert rec is not None and "source_truncated" in rec.draft_reason


# ---------------------------------------------------------------- C3 approval, C5, C7


class _as_steward:
    def __init__(self, *acls: str) -> None:
        self.p = AuthPrincipal(
            subject="bob", tenant_id="t", acl_groups=list(acls), roles={"steward", "reader"}, steward_domains=["finance/payments"]
        )

    def __enter__(self) -> None:
        self.tok = set_current_principal(self.p)

    def __exit__(self, *_: object) -> None:
        reset_current_principal(self.tok)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["rewrite_queued", "runbook_steps_missing(3/10)"])
async def test_incomplete_concepts_cannot_be_approved(reason: str) -> None:
    svc = await _seed()
    c = _concept().model_copy(update={"draft_reason": reason, "status": "draft", "kind": PageKind.RUNBOOK})
    await svc.vector_store.save_concepts([c])
    with _as_steward("exec"), pytest.raises(ValueError):
        await svc.review_concept("t", CID, "approve")


@pytest.mark.asyncio
async def test_hidden_and_missing_concepts_look_the_same_to_a_steward() -> None:
    svc = await _seed()
    errors = []
    for cid in (CID, "finance/payments/metric/does-not-exist"):
        with _as_steward("pay"), pytest.raises(PermissionError) as exc:
            await svc.review_concept("t", cid, "approve")
        errors.append(str(exc.value))
    for conf_id in ("cf", "no-such-conflict"):
        with _as_steward("pay"), pytest.raises(PermissionError) as exc:
            await svc.resolve_concept_conflict("t", conf_id)
        errors.append(str(exc.value))
    assert len(set(errors)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim",
    [
        {"text": "Volume includes everything.", "source_id": "nope", "quote": OPEN},
        {"text": "Volume includes everything.", "source_id": "s2", "quote": "This sentence is in no source."},
        {"text": "Volume is not reported daily.", "source_id": "s2", "quote": OPEN},
        {"text": "Volume is reported daily.", "source_id": "s2", "quote": ""},
    ],
)
async def test_steward_edits_need_a_real_source_and_quote(claim: dict) -> None:
    svc = await _seed()
    with _as_steward("exec"), pytest.raises(ValueError):
        await svc.review_concept("t", CID, "edit", edited_sections=[{"heading": "Definition", "claims": [claim]}])
    rec = await svc.get_concept("t", CID, caller_acl_groups=["exec"])
    assert rec is not None and rec.status == "stable"


# ---------------------------------------------------------------- C6


@pytest.mark.asyncio
@pytest.mark.parametrize("new_days,status", [("30", "resolved"), ("45", "open")])
async def test_resolved_conflict_reopens_only_when_its_text_changes(new_days: str, status: str) -> None:
    from enterprise_kg_fabric.page_scorer import PageScore

    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)

    async def build(days: str) -> None:
        pages, texts, scores = [], {}, []
        for kb, dom, d in (("k1", "finance/payments", days), ("k2", "finance/risk", "60")):
            pages.append(
                PageRecord(
                    tenant_id="t", kb_id=kb, page_id="p", doc_id="p", domain_path=dom, title="Dispute Window Policy",
                    chunk_ids=["c"], content_sha256=f"{kb}{d}", acl_groups=["public"], order_reliable=True,
                )  # fmt: skip
            )
            texts[f"{kb}::p"] = f"Customers must raise card disputes within {d} days of the statement date."
            scores.append(PageScore(kb_id=kb, page_id="p", kind=PageKind.POLICY, score=0.9, signals={"authority": 1.0, "demand": 1.0}))
        await svc.concepts.build_concepts_from_pages(
            "t", pages, scores, texts, all_tenant_pages={(p.kb_id, p.page_id): p for p in pages}
        )

    await build("30")
    (conf,) = await svc.vector_store.list_concept_conflicts("t")
    note = {"by": "human:ann", "note": "agreed"}
    await svc.vector_store.save_concept_conflicts([conf.model_copy(update={"status": "resolved", "resolution_notes": [note]})])
    await build(new_days)
    (after,) = await svc.vector_store.list_concept_conflicts("t")
    assert after.status == status
    assert after.resolution_notes == [note]
