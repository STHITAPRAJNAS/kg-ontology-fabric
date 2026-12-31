"""
Background jobs: a queue in the database, and the workers that empty it.

A job is stored with everything needed to run it, so any process can pick it up:

  QUEUED -> RUNNING -> COMPLETED | FAILED | CANCELLED
     ^         |
     +---------+  the worker died, or the job failed and may be tried again

One tenant has at most one RUNNING job, which the database enforces. A worker proves it is alive with
heartbeats. When they stop, the job goes back to the queue, and the `attempts` counter keeps the old
worker from writing over the new one if it was only slow. A job may fail or lose its worker three times
in a row. A finished batch and a new concept start that count again, so a build of many hours outlives
many restarts.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ..adapters.pgvector_store import MAX_JOB_ATTEMPTS as MAX_ATTEMPTS
from ..auth import AuthPrincipal, get_current_principal, reset_current_principal, set_current_principal
from ..llm_budget import LLMBudget
from ..models import JobRunAs, KGGraphBuildReport, SyncJobRecord, SyncJobStatus, utc_now_iso

if TYPE_CHECKING:
    from .ingestion_build_service import IngestionAndBuildService

logger = logging.getLogger(__name__)

ACTIVE = (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING)
RETRY_WAIT_SEC = 30.0
BUILD_PARAMS = frozenset(
    {
        "incremental", "validate_shacl", "allow_dynamic_emergent", "kb_ids", "max_chunks", "max_chunks_per_kb",
        "idempotency_key", "extraction_version", "verifier_mode", "page_selection", "llm_budget",
        "max_chunks_per_page", "scope",
    }
)
JobHandler = Callable[[SyncJobRecord], Awaitable["KGGraphBuildReport | int | None"]]


class JobBusyError(RuntimeError):
    """The tenant already has a job, and the caller did not want to wait in line."""


def runs_jobs_here() -> bool:
    """False for a web server whose jobs are run by separate `kg-fabric worker` processes."""
    raw = os.getenv("KG_FABRIC_JOB_WORKER", "embedded").strip().lower() or "embedded"
    if raw not in {"embedded", "external"}:
        raise ValueError(f"KG_FABRIC_JOB_WORKER must be 'embedded' or 'external', not '{raw}'.")
    return raw == "embedded"


def _later(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _public(job: SyncJobRecord) -> SyncJobRecord:
    """The caller's identity is kept to run the job, and is nobody else's business."""
    return job.model_copy(update={"run_as": None})


def _run_as(p: AuthPrincipal | None) -> JobRunAs | None:
    if p is None:
        return None
    return JobRunAs(
        subject=p.subject, tenant_id=p.tenant_id, acl_groups=list(p.acl_groups), roles=sorted(p.roles),
        is_admin=p.is_admin, steward_domains=list(p.steward_domains), is_service_account=p.is_service_account,
    )


def _has_loop() -> bool:
    """False when a coroutine is stepped by hand, as synchronous callers of the in-memory service do."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _JobLostError(Exception):
    """The job was cancelled, or belongs to another worker now."""


class JobService:
    def __init__(self, ingestion: IngestionAndBuildService) -> None:
        self.ing = ingestion
        self.worker_id = f"{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.handlers: dict[str, JobHandler] = {"build": self._run_build}
        self._poll_task: asyncio.Task[Any] | None = None

    @property
    def store(self) -> Any:
        return self.ing.vector_store

    @property
    def tasks(self) -> dict[str, asyncio.Task[Any]]:
        return self.ing.active_job_tasks

    # ---- submit, look up, cancel ------------------------------------------------

    async def submit(
        self,
        tenant_id: str,
        kind: str = "build",
        params: dict[str, Any] | None = None,
        *,
        if_busy: str = "refuse",
        priority: int = 0,
        delay_sec: float = 0.0,
        chunk_retries: int = 0,
        retry: bool | None = None,
        run_here: bool | None = None,
    ) -> SyncJobRecord:
        """
        `if_busy="refuse"` raises `JobBusyError` when the tenant has a job. `"queue"` waits in line, and
        such a job is also tried again after an error. A waiting job that would do the same work is
        returned instead of adding a second one.
        """
        if kind not in self.handlers:
            raise ValueError(f"Unknown job kind '{kind}'.")
        if if_busy not in {"refuse", "queue"}:
            raise ValueError("if_busy must be 'refuse' or 'queue'.")
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        if kind == "build":
            unknown = set(clean) - BUILD_PARAMS
            if unknown:
                raise ValueError(f"Unknown build settings: {sorted(unknown)}")
        tenant, _ = self.ing.security.enforce_principal(tenant_id, required_role="writer")
        now = utc_now_iso()
        job = SyncJobRecord(
            job_id=f"job_{uuid.uuid4().hex[:12]}", tenant_id=tenant, kind=kind, params=clean,
            incremental=bool(clean.get("incremental", True)), priority=max(0, min(9, int(priority))),
            run_after=_later(delay_sec) if delay_sec > 0 else now, resumable=True, retry_on_error=(if_busy == "queue") if retry is None else retry,
            chunk_retries=chunk_retries, run_as=_run_as(get_current_principal()), created_at=now, heartbeat_at=now,
        )
        stored = await self.store.enqueue_sync_job(job, refuse_if_busy=if_busy == "refuse")
        if stored is None:
            raise JobBusyError(f"An active build job is already queued or running for tenant '{tenant}'.")
        self.ing._sync_jobs[stored.job_id] = _public(stored)
        if stored.job_id == job.job_id and delay_sec <= 0 and (runs_jobs_here() if run_here is None else run_here):
            self._start(stored.job_id)
        return _public(stored)

    async def get(self, job_id: str) -> SyncJobRecord | None:
        job = await self.store.get_sync_job(job_id) or self.ing._sync_jobs.get(job_id)
        return _public(await self._settle_lost(job)) if job is not None else None

    async def list(self, tenant_id: str | None, limit: int, offset: int) -> list[SyncJobRecord]:
        jobs = await self.store.list_sync_jobs(tenant_id=tenant_id, limit=limit, offset=offset)
        return [_public(await self._settle_lost(j)) for j in jobs]

    async def cancel(self, job_id: str) -> SyncJobRecord | None:
        job = await self.store.get_sync_job(job_id)
        if job is None:
            return None
        self.ing.security.enforce_principal(job.tenant_id, required_role="writer")
        if job.status not in ACTIVE:
            return _public(job)
        self.ing._cancelled_job_ids.add(job_id)
        # Mark it first: another process that runs the job sees this at its next heartbeat.
        job.status, job.error, job.completed_at = SyncJobStatus.CANCELLED, "Cancelled by user", utc_now_iso()
        await self.store.save_sync_job(job)
        task = self.tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.ing._sync_jobs[job_id] = _public(job)
        return _public(job)

    async def _settle_lost(self, job: SyncJobRecord) -> SyncJobRecord:
        """Shows a job whose worker is gone as what it is: waiting for a new worker, or failed."""
        if job.status == SyncJobStatus.RUNNING or (job.status == SyncJobStatus.QUEUED and not job.resumable):
            if job.job_id not in self.tasks:
                settled = await self.store.recover_lost_sync_jobs(self.ing.job_stale_timeout_sec, job_id=job.job_id)
                return settled[0] if settled else job
        return job

    # ---- run ---------------------------------------------------------------------

    def _start(self, job_id: str | None = None) -> asyncio.Task[Any]:
        key = job_id or f"drain_{uuid.uuid4().hex[:8]}"
        task = asyncio.create_task(self._run_then_drain(job_id))
        self.tasks[key] = task
        task.add_done_callback(lambda t: self.tasks.pop(key, None) if self.tasks.get(key) is t else None)
        return task

    async def _run_then_drain(self, job_id: str | None) -> None:
        if not await self.run_next(job_id):
            return  # the tenant is busy: whoever runs that job takes this one next
        self._start()

    async def run_next(self, job_id: str | None = None) -> bool:
        """Takes one job from the queue and runs it to its end. False if there was nothing to take."""
        job = await self.store.claim_sync_job(self.worker_id, kinds=sorted(self.handlers), job_id=job_id)
        if job is None:
            return False
        await self._run(job)
        return True

    async def _run(self, job: SyncJobRecord) -> None:
        looped = _has_loop()
        p = job.run_as
        token = set_current_principal(
            AuthPrincipal(
                subject=p.subject, tenant_id=p.tenant_id, acl_groups=p.acl_groups, roles=set(p.roles),
                is_admin=p.is_admin, steward_domains=p.steward_domains, is_service_account=p.is_service_account,
            )
            if p is not None
            else None
        )
        work: Any
        try:
            work = self.handlers[job.kind](job)
            if looped:
                work = asyncio.ensure_future(work)
        finally:
            reset_current_principal(token)
        lost = False
        concepts = self.ing.concepts_saved(job.tenant_id)  # `work` has not begun yet: it runs at the next await

        async def beat() -> None:
            nonlocal lost, concepts
            while True:
                await asyncio.sleep(self.ing.job_heartbeat_interval_sec)
                try:
                    if job.kind == "build" and (now := self.ing.concepts_saved(job.tenant_id)) > concepts:
                        concepts = now
                        job.got_on()
                    job.progress = self.ing.progress_of(job.tenant_id) if job.kind == "build" else ""
                    alive = await self.store.beat_sync_job(job)
                except Exception as exc:  # the database may be back before the job counts as lost
                    logger.warning("Heartbeat of job %s failed: %s", job.job_id, exc)
                    continue
                if not alive:
                    lost = True
                    work.cancel()
                    return

        beating = asyncio.create_task(beat()) if looped else None
        self.ing._sync_jobs[job.job_id] = _public(job)
        started = utc_now_iso()
        try:
            result = await work
            if isinstance(result, KGGraphBuildReport):
                job.report = result
            elif result is not None:
                job.chunks_done = int(result)
            job.dlq_count = sum(1 for r in self.ing._dlq_records if r.tenant_id == job.tenant_id and r.failed_at >= started)
            job.status, job.error, job.completed_at, job.progress = SyncJobStatus.COMPLETED, None, utc_now_iso(), ""
        except (asyncio.CancelledError, _JobLostError) as exc:
            if lost or isinstance(exc, _JobLostError):
                logger.warning("Job %s stopped: it was cancelled or given to another worker.", job.job_id)
                return
            if job.job_id not in self.ing._cancelled_job_ids:
                # This process is shutting down. Give the job back instead of failing it.
                attempts, job.attempts = job.attempts, max(0, job.attempts - 1)
                job.status, job.run_after = SyncJobStatus.QUEUED, utc_now_iso()
                await asyncio.shield(self.store.finish_sync_job(job, attempts=attempts))
            raise
        except Exception as exc:
            logger.warning("Job %s (%s, tenant %s) failed on try %d: %s", job.job_id, job.kind, job.tenant_id, job.attempts, exc)
            job.error = str(exc) or type(exc).__name__
            if job.retry_on_error and job.tries < MAX_ATTEMPTS:
                job.status, job.run_after = SyncJobStatus.QUEUED, _later(RETRY_WAIT_SEC * 2 ** (job.tries - 1))
            else:
                job.status, job.completed_at = SyncJobStatus.FAILED, utc_now_iso()
        finally:
            if beating is not None:
                beating.cancel()
                await asyncio.gather(beating, return_exceptions=True)
        if not await self.store.finish_sync_job(job, attempts=job.attempts):
            return
        self.ing._sync_jobs[job.job_id] = _public(job)
        if job.status == SyncJobStatus.COMPLETED and job.dlq_count and job.retry_on_error and job.chunk_retries < MAX_ATTEMPTS:
            await self._retry_failed_chunks(job)

    async def _retry_failed_chunks(self, job: SyncJobRecord) -> None:
        """Failed chunks have no watermark, so another incremental build reads exactly those again."""
        now = utc_now_iso()
        params = {k: v for k, v in job.params.items() if k != "idempotency_key"}
        await self.store.enqueue_sync_job(
            SyncJobRecord(
                job_id=f"job_{uuid.uuid4().hex[:12]}", tenant_id=job.tenant_id, kind="build", params={**params, "incremental": True},
                priority=job.priority, run_after=_later(RETRY_WAIT_SEC * 2**job.chunk_retries), resumable=True, retry_on_error=True,
                chunk_retries=job.chunk_retries + 1, llm_calls_used=job.llm_calls_used, run_as=job.run_as, created_at=now, heartbeat_at=now,
            ),
            refuse_if_busy=False,
        )

    async def _run_build(self, job: SyncJobRecord) -> KGGraphBuildReport:
        with self.ing.keep_pages(job.tenant_id):
            return await self._run_batches(job)

    async def _run_batches(self, job: SyncJobRecord) -> KGGraphBuildReport:
        params = dict(job.params)
        incremental = bool(params.pop("incremental", True))
        limit = params.pop("llm_budget", None)
        budget = LLMBudget(max(0, int(limit) - job.llm_calls_used)) if limit is not None else None
        used_before = job.llm_calls_used

        def count_calls(report: KGGraphBuildReport) -> None:
            if budget is not None:
                job.llm_calls_used = used_before + budget.snapshot()["total_used"]
            else:
                job.llm_calls_used += sum(report.llm_calls_by_stage.values())

        if budget is not None:
            params["llm_budget"] = budget
        batch = self.ing.build_batch_chunks
        asked = int(params.pop("max_chunks", 0) or 0)
        if not incremental or not batch or params.get("idempotency_key"):
            report = await self.ing._invoke_build(
                tenant_id=job.tenant_id, incremental=incremental, **({"max_chunks": asked} if asked else {}), **params
            )
            job.chunks_done = report.delta_chunks_extracted
            count_calls(report)
            return report
        while True:
            size = min(batch, asked - job.chunks_done) if asked else batch
            report = await self.ing._invoke_build(
                tenant_id=job.tenant_id, incremental=True, refresh_communities=False, max_chunks=size, **params
            )
            job.batch_done(report.delta_chunks_extracted)
            count_calls(report)
            if not await self.store.beat_sync_job(job):
                raise _JobLostError
            if (
                report.delta_chunks_attempted < size
                or not report.delta_chunks_extracted
                or (asked and job.chunks_done >= asked)
            ):
                break
        if job.chunks_done and await self.ing.graph_store.count_entities(job.tenant_id) <= 25_000:
            await self.ing.refresh_tenant_communities(job.tenant_id)
        return report.model_copy(update={"delta_chunks_extracted": job.chunks_done})

    async def run_and_wait(self, tenant_id: str, params: dict[str, Any] | None = None, kind: str = "build") -> SyncJobRecord:
        """Queues a job and returns when it has ended, whoever ran it."""
        job = await self.submit(tenant_id, kind, params, if_busy="queue", priority=5, retry=False, run_here=False)
        while True:
            # In this task, so that the caller's own locks and context apply to the build
            await self.run_next(job.job_id)
            now = await self.store.get_sync_job(job.job_id)
            if now is None or now.status not in ACTIVE:
                if runs_jobs_here() and _has_loop():
                    self._start()
                return _public(now or job)
            await self.store.recover_lost_sync_jobs(self.ing.job_stale_timeout_sec)
            await asyncio.sleep(0.25)

    # ---- worker loop -----------------------------------------------------------------

    async def work(self, *, once: bool = False, poll_sec: float = 2.0, parallel: int = 1) -> int:
        """Runs jobs until cancelled, or with `once` until the queue is empty. Returns how many it ran."""
        done = 0

        async def lane() -> None:
            nonlocal done
            while True:
                try:
                    await self.store.recover_lost_sync_jobs(self.ing.job_stale_timeout_sec)
                    ran = await self.run_next()
                except Exception as exc:
                    logger.exception("The job worker could not reach the queue: %s", exc)
                    ran = False
                done += ran
                if not ran:
                    if once:
                        return
                    await asyncio.sleep(poll_sec)

        await asyncio.gather(*(lane() for _ in range(max(1, parallel))))
        return done

    def start_polling(self, poll_sec: float = 5.0) -> None:
        """For a web server that also runs jobs: picks up jobs that other processes left behind."""
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self.work(poll_sec=poll_sec))

    async def stop(self) -> None:
        tasks = [t for t in [self._poll_task, *self.tasks.values()] if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        self._poll_task = None
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.tasks.clear()

