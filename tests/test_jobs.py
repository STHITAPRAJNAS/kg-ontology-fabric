"""Background jobs: every setting arrives, several processes share the queue, and nothing is lost."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

import enterprise_kg_fabric.services.job_service as js
from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthPrincipal, get_current_principal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.models import KGGraphBuildReport, RawDocumentInput, SyncJobStatus, utc_now_iso
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

Q, R, DONE, FAILED, CANCELLED = SyncJobStatus.QUEUED, SyncJobStatus.RUNNING, SyncJobStatus.COMPLETED, SyncJobStatus.FAILED, SyncJobStatus.CANCELLED


def _svc(like: EnterpriseKGOntologyService | None = None, **kw: Any) -> EnterpriseKGOntologyService:
    if like is not None:
        kw |= {"vector_store": like.vector_store, "graph_store": like.graph_store}
    s = EnterpriseKGOntologyService(canonical_embedding_dim=64, job_heartbeat_interval_sec=0.2, **kw)
    return s


def _report(**kw: Any) -> KGGraphBuildReport:
    base = {n: ("t" if f.annotation is str else 0) for n, f in KGGraphBuildReport.model_fields.items() if f.is_required()}
    return KGGraphBuildReport(**{**base, **kw})


class _Build:
    """Stands in for a build: records its settings, and can be held or made to fail."""

    def __init__(self, svc: EnterpriseKGOntologyService, fail: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.who: list[AuthPrincipal | None] = []
        self.open = asyncio.Event()
        self.open.set()
        self.fail = fail
        svc.ingestion._invoke_build = self  # type: ignore[method-assign]

    async def __call__(self, **kw: Any) -> KGGraphBuildReport:
        self.calls.append(kw)
        self.who.append(get_current_principal())
        await self.open.wait()
        if self.fail:
            self.fail -= 1
            raise RuntimeError("model down")
        return _report(tenant_id=kw["tenant_id"])


async def _until(svc: EnterpriseKGOntologyService, job_id: str, *states: SyncJobStatus, sec: float = 5):
    for _ in range(int(sec / 0.02)):
        job = await svc.get_sync_job_async(job_id)
        if job.status in states:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job is {job.status}, wanted {states}")


# ---- the three bugs ---------------------------------------------------------


@pytest.mark.asyncio
async def test_every_build_setting_reaches_the_job() -> None:
    svc = _svc()
    build = _Build(svc)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_kg_fabric_app(service=svc)), base_url="http://t") as c:
        body = {"tenant_id": "a", "scope": "okf", "llm_budget": 5, "kb_ids": ["k1"], "page_selection": "all", "verifier_mode": "fuzzy", "max_chunks_per_page": 3}
        r = await c.post("/v1/jobs/build", json=body)
        assert r.status_code == 202 and r.json()["params"]["scope"] == "okf"
        await _until(svc, r.json()["job_id"], DONE)
        await c.post("/v1/jobs/build", json={**body, "wait": True})
    for call in build.calls:
        assert (call["scope"], call["kb_ids"], call["page_selection"], call["verifier_mode"], call["max_chunks_per_page"]) == ("okf", ["k1"], "all", "fuzzy", 3)
        assert call["llm_budget"].max_calls == 5
    assert len(build.calls) == 2


def test_no_build_setting_can_be_forgotten_again() -> None:
    from enterprise_kg_fabric.api_models import BuildGraphRequest

    assert set(BuildGraphRequest.model_fields) - {"tenant_id", "wait", "if_busy", "priority"} == js.BUILD_PARAMS


@pytest.mark.asyncio
async def test_a_waiting_caller_keeps_the_job_alive() -> None:
    svc = _svc()
    build = _Build(svc)
    build.open.clear()
    svc.ingestion.job_stale_timeout_sec = 0.5
    waiting = asyncio.create_task(svc.execute_tracked_build_job("b"))
    await asyncio.sleep(1.0)
    other = _svc(svc)
    other.ingestion.job_stale_timeout_sec = 0.5
    assert [j.status for j in await other.list_sync_jobs_async("b")] == [R], "it is running, not lost"
    build.open.set()
    assert (await waiting).status == DONE


@pytest.mark.asyncio
async def test_one_broken_source_does_not_stop_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _svc()
    build = _Build(svc)

    class Conn:
        enabled = True

        def __init__(self, cid: str) -> None:
            self.connector_id = cid

    async def conns(tenant: str | None = None) -> list[Conn]:
        if tenant == "t2":
            raise RuntimeError("settings unreadable")
        return [Conn("bad"), Conn("good")] if tenant == "t1" else []

    synced = []

    async def sync(**kw: Any):
        if kw["connector_id"] == "bad":
            raise RuntimeError("warehouse down")
        synced.append(kw["connector_id"])
        return type("R", (), {"tables_crawled": 1, "tables_added": 0, "tables_dropped": 0})()

    monkeypatch.setattr(svc.vector_store, "list_warehouse_connectors", conns)
    monkeypatch.setattr(svc.ingestion, "sync_warehouse_connector", sync)
    out = await svc.run_scheduled_sync_cycle(["t1", "t2", "t3"])
    assert set(out["tenants_synced"]) == {"t1", "t3"} and "settings unreadable" in out["tenants_failed"]["t2"]
    assert "warehouse down" in out["tenants_synced"]["t1"]["connectors_synced"]["bad"]["error"] and synced == ["good"]
    assert {c["tenant_id"] for c in build.calls} == {"t1", "t3"}


# ---- the queue ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_jobs_wait_in_line_by_priority_and_equal_work_is_not_added_twice() -> None:
    svc = _svc()
    build = _Build(svc)
    build.open.clear()
    first = await svc.submit_async_build_job("a", scope="graph")
    await _until(svc, first.job_id, R)
    with pytest.raises(RuntimeError, match="already queued"):
        await svc.submit_async_build_job("a")
    low = await svc.submit_async_build_job("a", kb_ids=["low"], if_busy="queue")
    high = await svc.submit_async_build_job("a", kb_ids=["high"], if_busy="queue", priority=9)
    again = await svc.submit_async_build_job("a", kb_ids=["low"], if_busy="queue")
    assert again.job_id == low.job_id and len(await svc.list_sync_jobs_async("a")) == 3
    build.open.set()
    await _until(svc, low.job_id, DONE)
    await _until(svc, high.job_id, DONE)
    assert [c.get("kb_ids") for c in build.calls] == [None, ["high"], ["low"]]


@pytest.mark.asyncio
async def test_a_web_server_can_leave_jobs_to_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    web = _svc()
    on_web = _Build(web)
    worker = _svc(web)
    on_worker = _Build(worker)
    jobs = [await web.submit_async_build_job(t) for t in ("a", "b")]
    await asyncio.sleep(0.1)
    assert (await web.get_sync_job_async(jobs[0].job_id)).status == Q
    assert await worker.ingestion.jobs.work(once=True) == 2
    assert not on_web.calls and len(on_worker.calls) == 2
    assert (await web.get_sync_job_async(jobs[1].job_id)).status == DONE


@pytest.mark.asyncio
async def test_a_job_survives_the_death_of_its_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    one = _svc()
    _Build(one)
    job = await one.submit_async_build_job("a", llm_budget=10)
    taken = await one.vector_store.claim_sync_job("dead", ["build"])
    taken.llm_calls_used, taken.heartbeat_at = 7, "2020-01-01T00:00:00+00:00"
    assert await one.vector_store.finish_sync_job(taken, 1)
    two = _svc(one)
    build = _Build(two)
    seen = await two.get_sync_job_async(job.job_id)
    assert seen.status == Q and "heartbeat" in seen.error
    assert await two.ingestion.jobs.work(once=True) == 1
    done = await two.get_sync_job_async(job.job_id)
    assert (done.status, done.attempts, done.error) == (DONE, 2, None)
    assert build.calls[0]["llm_budget"].max_calls == 3, "calls of the first try count"
    assert not await one.vector_store.finish_sync_job(taken, 1), "the old worker may not write over the new one"


@pytest.mark.asyncio
async def test_a_job_that_kills_every_worker_ends_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    svc = _svc()
    job = await svc.submit_async_build_job("a")
    for _ in range(js.MAX_ATTEMPTS):
        got = await svc.vector_store.claim_sync_job("w", ["build"])
        got.heartbeat_at = "2020-01-01T00:00:00+00:00"
        await svc.vector_store.finish_sync_job(got, got.attempts)
        await svc.vector_store.recover_lost_sync_jobs(1)
    assert (await svc.get_sync_job_async(job.job_id)).status == FAILED


class _Batches:
    """Every batch reads two passages. After each one the worker may die, or the model may be down."""

    def __init__(self, svc: EnterpriseKGOntologyService, batches: int, fail_before: tuple[int, ...] = ()) -> None:
        self.left, self.fails, self.calls = batches, set(fail_before), 0
        svc.ingestion.build_batch_chunks = 2
        svc.ingestion._invoke_build = self  # type: ignore[method-assign]

    async def __call__(self, **kw: Any) -> KGGraphBuildReport:
        self.calls += 1
        if self.calls in self.fails:
            raise RuntimeError("model down")
        self.left -= 1
        n = 2 if self.left else 1
        return _report(tenant_id=kw["tenant_id"], delta_chunks_attempted=n, delta_chunks_extracted=n)


@pytest.mark.asyncio
async def test_a_long_job_that_gets_on_survives_any_number_of_lost_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    svc = _svc()
    job = await svc.submit_async_build_job("a")
    store, jobs = svc.vector_store, svc.ingestion.jobs
    real = store.beat_sync_job
    batches = _Batches(svc, batches=7)

    async def dies_after_a_batch(j):
        await real(j)
        lost = await store.get_sync_job(j.job_id)
        lost.heartbeat_at = "2020-01-01T00:00:00+00:00"
        await store.finish_sync_job(lost, lost.attempts)
        return False  # this process is gone and saves nothing more

    monkeypatch.setattr(store, "beat_sync_job", dies_after_a_batch)
    for n in range(1, 6):
        assert await jobs.run_next()
        await store.recover_lost_sync_jobs(1)
        now = await store.get_sync_job(job.job_id)
        assert (now.status, now.attempts, now.chunks_done) == (Q, n, 2 * n)
    monkeypatch.setattr(store, "beat_sync_job", real)
    assert await jobs.run_next()
    done = await store.get_sync_job(job.job_id)
    assert (done.status, done.attempts, done.chunks_done, batches.left) == (DONE, 6, 13, 0)


@pytest.mark.asyncio
async def test_a_job_that_got_on_and_then_kills_every_worker_still_ends_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    svc = _svc()
    job = await svc.submit_async_build_job("a")
    store = svc.vector_store
    got = await store.claim_sync_job("w", ["build"])
    got.batch_done(200)
    assert got.tries == 1, "the try that got on counts as the first one"
    for _ in range(js.MAX_ATTEMPTS):
        assert got is not None
        got.heartbeat_at = "2020-01-01T00:00:00+00:00"
        await store.finish_sync_job(got, got.attempts)
        await store.recover_lost_sync_jobs(1)
        got = await store.claim_sync_job("w", ["build"])
    assert got is None and (await svc.get_sync_job_async(job.job_id)).status == FAILED


@pytest.mark.asyncio
async def test_errors_far_apart_do_not_add_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(js, "RETRY_WAIT_SEC", 0.0)
    svc = _svc()
    _Batches(svc, batches=6, fail_before=(2, 4, 6, 8))
    job = await svc.submit_async_build_job("a", if_busy="queue")
    done = await _until(svc, job.job_id, DONE, FAILED)
    assert (done.status, done.attempts, done.chunks_done) == (DONE, 5, 11)


@pytest.mark.asyncio
async def test_a_slow_worker_stops_when_its_job_was_given_away() -> None:
    svc = _svc()
    build = _Build(svc)
    build.open.clear()
    job = await svc.submit_async_build_job("a")
    await _until(svc, job.job_id, R)
    raw = await svc.vector_store.get_sync_job(job.job_id)
    raw.attempts += 1
    raw.worker_id = "other"
    await svc.vector_store.save_sync_job(raw)
    await asyncio.sleep(0.5)
    assert not svc._active_job_tasks and (await svc.vector_store.get_sync_job(job.job_id)).worker_id == "other"


@pytest.mark.asyncio
async def test_errors_are_retried_later_and_not_forever(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(js, "RETRY_WAIT_SEC", 0.0)
    svc = _svc()
    build = _Build(svc, fail=2)
    job = await svc.submit_async_build_job("a", if_busy="queue")
    done = await _until(svc, job.job_id, DONE, FAILED)
    assert (done.status, done.attempts, len(build.calls)) == (DONE, 3, 3)
    build.fail = 99
    job = await svc.submit_async_build_job("a", if_busy="queue")
    done = await _until(svc, job.job_id, DONE, FAILED)
    assert (done.status, done.attempts, done.error) == (FAILED, 3, "model down")
    job = await svc.submit_async_build_job("a")
    done = await _until(svc, job.job_id, DONE, FAILED)
    assert (done.status, done.attempts) == (FAILED, 1), "without queueing, an error is reported at once"


@pytest.mark.asyncio
async def test_failed_chunks_are_read_again_and_their_records_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(js, "RETRY_WAIT_SEC", 0.0)
    svc = _svc()
    await svc.ingest_raw_documents([RawDocumentInput(doc_id=f"d{i}", kb_id="k", tenant_id="a", title=f"d{i}", content=f"payment-router-{i} depends on ledger-db-{i}.") for i in range(3)])
    real, bad = svc.kg_extractor.extract_from_chunk, {"left": 1}

    def flaky(chunk, tbox, allow_dynamic_emergent=True):
        if bad["left"]:
            bad["left"] -= 1
            raise RuntimeError("cut answer")
        return real(chunk, tbox, allow_dynamic_emergent=allow_dynamic_emergent)

    monkeypatch.setattr(svc.kg_extractor, "extract_from_chunk", flaky)
    job = await svc.submit_async_build_job("a", if_busy="queue")
    assert (await _until(svc, job.job_id, DONE)).dlq_count == 1
    for _ in range(200):
        jobs = await svc.list_sync_jobs_async("a")
        if len(jobs) == 2 and all(j.status == DONE for j in jobs):
            break
        await asyncio.sleep(0.02)
    assert len(jobs) == 2 and not await svc.list_dlq_records_async("a")
    assert len(await svc.graph_store.get_all_edges("a", active_only=True)) == 3


@pytest.mark.asyncio
async def test_a_job_runs_with_the_rights_of_the_person_who_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    svc = _svc()
    build = _Build(svc)
    tok = set_current_principal(AuthPrincipal(subject="ann", tenant_id="a", acl_groups=["treasury"], roles={"reader", "writer"}))
    try:
        job = await svc.submit_async_build_job("a")
        assert job.run_as is None and "treasury" not in (await svc.list_sync_jobs_async("a"))[0].model_dump_json()
    finally:
        reset_current_principal(tok)
    await svc.ingestion.jobs.work(once=True)
    assert (build.who[0].subject, build.who[0].acl_groups, build.who[0].is_admin) == ("ann", ["treasury"], False)
    assert get_current_principal() is None


@pytest.mark.asyncio
async def test_shutting_down_gives_the_job_back() -> None:
    one = _svc()
    build = _Build(one)
    build.open.clear()
    job = await one.submit_async_build_job("a")
    await _until(one, job.job_id, R)
    await one.close()
    back = await one.vector_store.get_sync_job(job.job_id)
    assert (back.status, back.attempts) == (Q, 0)
    two = _svc(one)
    _Build(two)
    assert await two.ingestion.jobs.work(once=True) == 1


@pytest.mark.asyncio
async def test_cancel_works_from_another_process_and_while_waiting() -> None:
    one = _svc()
    build = _Build(one)
    build.open.clear()
    running = await one.submit_async_build_job("a")
    waiting = await one.submit_async_build_job("a", if_busy="queue", scope="okf")
    await _until(one, running.job_id, R)
    two = _svc(one)
    for j in (waiting, running):
        assert (await two.cancel_sync_job(j.job_id)).status == CANCELLED
    await asyncio.sleep(0.5)
    build.open.set()
    await asyncio.sleep(0.1)
    assert {(await one.get_sync_job_async(j.job_id)).status for j in (running, waiting)} == {CANCELLED}
    assert len(build.calls) == 1 and not one._active_job_tasks


@pytest.mark.asyncio
async def test_unknown_settings_are_refused() -> None:
    svc = _svc()
    with pytest.raises(ValueError, match="llm_buget"):
        await svc.submit_async_build_job("a", llm_buget=3)
    with pytest.raises(ValueError, match="kind"):
        await svc.ingestion.jobs.submit("a", "nope")


@pytest.mark.asyncio
async def test_one_budget_covers_all_batches() -> None:
    svc = _svc()
    build = _Build(svc)
    svc.build_batch_chunks = 2
    seen = []

    async def batches(**kw: Any) -> KGGraphBuildReport:
        seen.append((kw["max_chunks"], id(kw["llm_budget"])))
        kw["llm_budget"].reserve("EXTRACTION")
        return _report(tenant_id="a", delta_chunks_extracted=kw["max_chunks"], delta_chunks_attempted=kw["max_chunks"])

    svc.ingestion._invoke_build = batches  # type: ignore[method-assign]
    job = await svc.submit_async_build_job("a", llm_budget=100, max_chunks=5)
    done = await _until(svc, job.job_id, DONE)
    assert [n for n, _ in seen] == [2, 2, 1] and len({b for _, b in seen}) == 1
    assert (done.chunks_done, done.llm_calls_used) == (5, 3) and not build.calls


@pytest.mark.asyncio
async def test_calls_are_counted_without_a_limit_too() -> None:
    """A job without `llm_budget` said that it had made no call, whatever it cost."""
    svc = _svc()
    svc.build_batch_chunks = 2

    async def batches(**kw: Any) -> KGGraphBuildReport:
        n = kw["max_chunks"]
        return _report(tenant_id="a", delta_chunks_extracted=n, delta_chunks_attempted=n, llm_calls_by_stage={"EXTRACTION": n, "CLAIM_CHECK": 1})

    svc.ingestion._invoke_build = batches  # type: ignore[method-assign]
    done = await _until(svc, (await svc.submit_async_build_job("a", max_chunks=5)).job_id, DONE)
    assert done.llm_calls_used == 5 + 3
    done = await _until(svc, (await svc.submit_async_build_job("a", max_chunks=5, incremental=False)).job_id, DONE)
    assert done.llm_calls_used == 5 + 1


def test_utc_now_sorts_with_run_after() -> None:
    assert js._later(60) > utc_now_iso()


@pytest.mark.asyncio
async def test_the_heartbeat_goes_on_while_a_build_scores_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scoring thousands of pages once took longer than a job may be silent, and the job was given up three times."""
    import time

    from enterprise_kg_fabric import page_scorer

    svc = _svc()
    await svc.ingest_raw_documents([RawDocumentInput(doc_id="d", kb_id="k", tenant_id="t", title="Refund policy", content="Refunds are paid within ten days. " * 20)])
    real, beats = page_scorer.score_pages, []

    def slow(*a: Any, **kw: Any) -> Any:
        beats.append(0)
        time.sleep(1.2)
        beats.append(seen["n"])
        return real(*a, **kw)

    seen = {"n": 0}
    beat = svc.vector_store.beat_sync_job

    async def counted(job: Any) -> bool:
        seen["n"] += 1
        return await beat(job)

    monkeypatch.setattr(page_scorer, "score_pages", slow)
    monkeypatch.setattr(svc.vector_store, "beat_sync_job", counted)
    job = await svc.submit_async_build_job(tenant_id="t", page_selection="scored")
    await _until(svc, job.job_id, DONE)
    assert beats[1] >= 3


@pytest.mark.asyncio
@pytest.mark.parametrize("use_live_llm", [True, False])
async def test_the_event_loop_is_free_while_tables_are_read(use_live_llm: bool) -> None:
    """Tables need no LLM. 800 of them in one batch once stopped every other request for 37 seconds."""
    import time

    from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
    from enterprise_kg_fabric.models import EnterpriseCompiledTBox, VectorChunkRecord

    class Slow(StructuredLLMExtractorAdapter):
        def extract_from_chunk(self, chunk: Any, tbox: Any, **kw: Any) -> Any:
            time.sleep(0.05)
            return chunk.chunk_id

    tables = [VectorChunkRecord(chunk_id=str(i), kb_id="k", doc_id="d", text="t", metadata={"zero_model_parsed": True}) for i in range(10)]
    longest = 0.0

    async def watch() -> None:
        nonlocal longest
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.005)
            longest = max(longest, time.perf_counter() - t0)

    watching = asyncio.create_task(watch())
    await asyncio.sleep(0.02)
    llm = Slow(provider="ollama", model_name="fake", use_live_llm=use_live_llm)
    out = await llm.extract_batch_async(tables, EnterpriseCompiledTBox(), max_concurrency=1)
    watching.cancel()
    assert [r for _, r in out] == [str(i) for i in range(10)]
    assert longest < 0.25, "ten tables take half a second"
