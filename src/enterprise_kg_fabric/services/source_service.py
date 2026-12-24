"""
Keeps knowledge bases equal to their Confluence and SharePoint sources: new and changed pages, removed
pages, and who may read each page.

Rules that keep content from leaking or getting lost:
- A page whose permissions cannot be read is visible to nobody.
- When a page changed and its readers changed too, the old text and its facts go away first. They must
  not become visible to the new readers.
- A source that cannot be read changes nothing. A sync that would remove too many pages removes none.
"""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..auth import get_current_principal
from ..connectors import ContentSourceConfig, SourceItem, build_connector, validate_source
from ..connectors.base import ENV_FIELDS, NOBODY, SourceDenied, SourceError
from ..models import RawDocumentInput, SyncJobRecord, utc_now_iso

from .job_service import ACTIVE, JobBusyError

if TYPE_CHECKING:
    from .ingestion_build_service import IngestionAndBuildService

logger = logging.getLogger(__name__)
BATCH = 20
FEW = 5  # up to this many removals never count as "too many"


def _older(iso: str | None, minutes: float) -> bool:
    if not iso:
        return True
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds() >= minutes * 60


class SourceService:
    def __init__(self, ingestion: IngestionAndBuildService) -> None:
        self.ing = ingestion
        self.transport: Any = None  # tests put a simulated server here
        ingestion.jobs.handlers["source_sync"] = self._run_job

    @property
    def store(self) -> Any:
        return self.ing.vector_store

    # ---- settings ---------------------------------------------------------------

    def _admin(self, tenant_id: str) -> str:
        tenant, _ = self.ing.security.enforce_principal(tenant_id, required_role="writer")
        if get_current_principal() is not None:
            self.ing.security.require_platform_admin()
        return tenant

    async def register(self, cfg: ContentSourceConfig) -> ContentSourceConfig:
        cfg = cfg.model_copy(update={"tenant_id": self._admin(cfg.tenant_id)})
        validate_source(cfg)
        old = next((c for c, _ in await self.store.list_content_sources(cfg.tenant_id) if c.source_id == cfg.source_id), None)
        if old is not None and (old.kb_id, old.kind, old.site_id, old.base_url_env) != (cfg.kb_id, cfg.kind, cfg.site_id, cfg.base_url_env):
            if await self.store.load_source_items(cfg.tenant_id, cfg.source_id):
                raise ValueError("A source with content cannot move to another site or knowledge base. Delete it and add a new one.")
        await self.store.save_content_source(cfg)
        return cfg

    async def _find(self, tenant: str, source_id: str) -> tuple[ContentSourceConfig, dict[str, Any]]:
        for cfg, state in await self.store.list_content_sources(tenant):
            if cfg.source_id == source_id:
                return cfg, state
        raise KeyError(f"Source '{source_id}' not found.")

    async def list(self, tenant_id: str) -> list[dict[str, Any]]:
        tenant, _ = self.ing.security.enforce_principal(tenant_id, required_role="reader")
        p = get_current_principal()
        hide = set() if p is None or p.is_platform_admin else {*ENV_FIELDS, "principal_map", "everyone"}
        return [
            {**cfg.model_dump(exclude=hide), "last_sync": _for_reader(state.get("last_sync"), bool(hide)), "last_error": state.get("last_error")}
            for cfg, state in await self.store.list_content_sources(tenant)
        ]

    async def delete(self, tenant_id: str, source_id: str) -> dict[str, Any]:
        """Also removes the pages: nobody would keep their permissions up to date any more."""
        tenant = self._admin(tenant_id)
        cfg, state = await self._find(tenant, source_id)
        jobs = await self.store.list_sync_jobs(tenant_id=tenant, limit=200, offset=0)
        if any(j.status in ACTIVE and j.kind == "source_sync" and j.params.get("source_id") == source_id for j in jobs):
            raise JobBusyError(f"Source '{source_id}' is being synced. Wait for the job, or cancel it first.")
        await self.store.save_content_source(cfg.model_copy(update={"enabled": False}), state)
        items = await self.store.load_source_items(tenant, source_id)
        await self._remove(tenant, cfg, list(items.values()))
        await self.store.delete_content_source(tenant, source_id)
        return {"deleted": True, "source_id": source_id, "items_removed": len(items)}

    # ---- starting a sync ----------------------------------------------------------

    async def submit(self, tenant_id: str, source_id: str, *, build: bool = True, allow_large_delete: bool = False) -> SyncJobRecord:
        tenant, _ = self.ing.security.enforce_principal(tenant_id, required_role="writer")
        if allow_large_delete:
            self._admin(tenant)
        cfg, _ = await self._find(tenant, source_id)
        if not cfg.enabled:
            raise ValueError(f"Source '{source_id}' is turned off.")
        params = {"source_id": source_id, "build": build, "allow_large_delete": allow_large_delete}
        return await self.ing.jobs.submit(tenant, "source_sync", params, if_busy="queue")

    async def _run_job(self, job: SyncJobRecord) -> int:
        report = await self.sync(job.tenant_id, job.params["source_id"], allow_large_delete=bool(job.params.get("allow_large_delete")))
        changed = report["added"] + report["updated"] + report["removed"]
        if job.params.get("build") and changed:
            await self.ing.jobs.submit(job.tenant_id, "build", {"incremental": True}, if_busy="queue")
        return changed

    async def sync_due(self, tenant: str) -> dict[str, Any]:
        """For the scheduled cycle, which builds afterwards. Runs through the queue, so that one sync runs at a time."""
        out: dict[str, Any] = {}
        for cfg, state in await self.store.list_content_sources(tenant):
            if not cfg.enabled or not _older(state.get("tried_at"), cfg.sync_every_minutes):
                continue
            try:
                job = await self.ing.jobs.run_and_wait(tenant, {"source_id": cfg.source_id, "build": False, "allow_large_delete": False}, "source_sync")
                out[cfg.source_id] = {"job_id": job.job_id, "status": job.status.value, **({"error": job.error} if job.error else {})}
            except Exception as exc:  # the other sources and the build still run
                logger.warning("Sync of source %s of tenant %s failed: %s", cfg.source_id, tenant, exc)
                out[cfg.source_id] = {"error": str(exc) or type(exc).__name__}
        return out

    # ---- the sync --------------------------------------------------------------------

    async def check(self, tenant_id: str, source_id: str) -> dict[str, Any]:
        """Reads the source and says what a sync would do, without changing anything."""
        return await self.sync(self._admin(tenant_id), source_id, dry_run=True)

    async def sync(self, tenant: str, source_id: str, *, dry_run: bool = False, allow_large_delete: bool = False) -> dict[str, Any]:
        tenant, _ = self.ing.security.enforce_principal(tenant, required_role="writer")
        cfg, state = await self._find(tenant, source_id)
        if not cfg.enabled and not dry_run:
            raise ValueError(f"Source '{source_id}' is turned off.")
        started = utc_now_iso()
        source = None
        try:
            source = build_connector(cfg, self.transport)
            report = await self._sync(tenant, cfg, state, source, dry_run, allow_large_delete)
        except Exception as exc:
            if not dry_run:
                await self.store.save_content_source(cfg, {**state, "tried_at": started, "last_error": str(exc) or type(exc).__name__})
            raise
        finally:
            if source is not None:
                await source.close()
        if not dry_run:
            report["at"] = started
            await self.store.save_content_source(cfg, {**state, "tried_at": started, "last_sync": report, "last_error": None})
        return report

    async def _sync(
        self, tenant: str, cfg: ContentSourceConfig, state: dict[str, Any], source: Any, dry_run: bool, allow_large_delete: bool
    ) -> dict[str, Any]:
        known: dict[str, SourceItem] = await self.store.load_source_items(tenant, cfg.source_id)
        full = _older(state.get("full_scan_at"), cfg.full_scan_hours * 60)
        scan_started = utc_now_iso()
        scan = await source.scan(known, state, full)
        gone = [known[i] for i in scan.deleted if i in known]
        held = not allow_large_delete and len(gone) > FEW and len(gone) > cfg.max_delete_fraction * len(known)

        todo: list[SourceItem] = []
        listed = {i.item_id: i for i in scan.items}
        recheck = 0
        for iid in sorted({*listed, *known} - scan.deleted):
            old, now = known.get(iid), listed.get(iid)
            if old is None:
                todo.append(now.model_copy(update={"tenant_id": tenant, "source_id": cfg.source_id}))  # type: ignore[union-attr]
                continue
            item = old
            if now is not None:
                # Where the page sits decides who may read it, so that is always taken over
                item = old.model_copy(update=now.model_dump(include={"container", "parent_id", "parent_type", "title", "url", "extra", "version"}))
                item.title = now.title or old.title  # some sources know the title only after reading
            if item.version != old.version or item.title != old.title or old.error:
                todo.append(item)
            elif _older(old.acl_checked_at, cfg.permission_refresh_minutes):
                recheck += 1
                todo.append(item)

        count: Counter[str] = Counter()
        skipped: Counter[str] = Counter()
        failed: list[dict[str, str]] = []
        nobody: list[str] = []
        examples: list[dict[str, Any]] = []
        size = max(1, int(getattr(source, "batch_size", BATCH)))
        work = todo[:BATCH] if dry_run else todo
        if not dry_run and not held:
            await self._remove(tenant, cfg, gone)
        for start in range(0, len(work), size):
            part = work[start : start + size]
            read = await asyncio.gather(*(self._read(source, known.get(i.item_id), i) for i in part))
            docs: list[RawDocumentInput] = []
            grants: list[dict[str, Any]] = []
            retire: list[str] = []
            for item, (loaded, tokens, error) in zip(part, read):
                old = known.get(item.item_id)
                widened = old is not None and tokens != old.acl_groups
                item.acl_groups, item.acl_checked_at, item.error = tokens, scan_started, error
                if tokens == [NOBODY]:
                    nobody.append(item.title or item.item_id)
                if error:
                    failed.append({"title": item.title or item.item_id, "error": error})
                if dry_run:
                    examples.append({"title": item.title, "readers": tokens, "skipped": loaded.skipped if loaded else None})
                    continue
                if widened:
                    count["permissions_changed"] += 1
                if loaded is None:  # only the permissions were read, or the text could not be
                    if widened and error:
                        # The page changed but its new text is not here: the old text is not for new readers
                        retire += item.chunk_ids
                        item.chunk_ids = []
                    elif widened and item.chunk_ids:
                        grants.append({"kb_id": cfg.kb_id, "chunk_ids": item.chunk_ids, "acl_groups": tokens})
                    continue
                count["added" if old is None else "updated"] += 1
                item.skipped = loaded.skipped or (None if loaded.text.strip() else "empty")
                if item.skipped:
                    skipped[item.skipped] += 1
                    retire += item.chunk_ids
                    item.chunk_ids = []
                    continue
                if widened:
                    retire += item.chunk_ids
                    item.chunk_ids = []
                docs.append(
                    RawDocumentInput(
                        doc_id=f"{cfg.source_id}-{item.item_id}", kb_id=cfg.kb_id, tenant_id=tenant, domain_tag=cfg.domain_tag, title=item.title,
                        source_uri=item.url, content=loaded.text, acl_groups=tokens, metadata={**loaded.metadata, "source_id": cfg.source_id},
                    )
                )
            if dry_run:
                break
            if grants:
                await self.ing._apply_acl_grants(tenant, grants)
            await self._retire(tenant, cfg.kb_id, retire)
            if docs:
                by_doc: dict[str, list[str]] = {}
                chunks, refused = await self._ingest(docs)
                for c in chunks:
                    by_doc.setdefault(c.doc_id, []).append(c.chunk_id)
                left: list[str] = []
                still_old: list[dict[str, Any]] = []
                for item in part:
                    if (why := refused.get(f"{cfg.source_id}-{item.item_id}")) is not None:
                        old = known.get(item.item_id)
                        item.error = why  # read again at the next sync
                        count["added" if old is None else "updated"] -= 1
                        failed.append({"title": item.title or item.item_id, "error": why})
                        if item.chunk_ids:  # the old text stays, under the readers of today
                            still_old.append({"kb_id": cfg.kb_id, "chunk_ids": item.chunk_ids, "acl_groups": item.acl_groups})
                        continue
                    new = by_doc.get(f"{cfg.source_id}-{item.item_id}")
                    if new is not None:
                        left += set(item.chunk_ids) - set(new)
                        item.chunk_ids = new
                await self._retire(tenant, cfg.kb_id, left)
                if still_old:
                    await self.ing._apply_acl_grants(tenant, still_old)
            # After every batch, so that a sync that is stopped goes on where it was
            await self.store.save_source_items(part)

        if not dry_run and not held:
            if scan.state:
                state.update(scan.state)
            if full:
                state["full_scan_at"] = scan_started
        warnings = sorted(source.warnings)
        if held:
            warnings.insert(
                0, f"{len(gone)} of {len(known)} items are gone from the source. Nothing was removed, because that is more than "
                f"{cfg.max_delete_fraction:.0%}. If it is right, an administrator can sync again with allow_large_delete.",
            )
        return {
            "status": "partial" if held or failed else "ok",
            "items_in_source": len(known) - len(gone) + sum(1 for i in listed if i not in known),
            "added": count["added"], "updated": count["updated"], "permissions_checked": len(work),
            "permissions_changed": count["permissions_changed"], "removed": 0 if held or dry_run else len(gone),
            "removals_held": len(gone) if held else 0, "skipped": dict(skipped), "failed": failed[:20], "failed_count": len(failed),
            "readable_by_nobody": len(nobody), "readable_by_nobody_examples": nobody[:5], "warnings": warnings[:20],
            **({"would_read": len(todo) - recheck, "would_remove": len(gone), "examples": examples} if dry_run else {}),
        }

    async def _ingest(self, docs: list[RawDocumentInput]) -> tuple[list[Any], dict[str, str]]:
        """Stores the documents. If the content of one is refused, only that one is left out."""
        try:
            return await self.ing.ingest_raw_documents(docs), {}
        except Exception as exc:
            # Class 22 of PostgreSQL is "data exception". Everything else is not the fault of a document
            if not isinstance(exc, ValueError) and not str(getattr(exc, "sqlstate", "") or "").startswith("22"):
                raise
            if len(docs) == 1:
                return [], {docs[0].doc_id: f"{type(exc).__name__}: {exc}"[:300]}
        half = len(docs) // 2
        a, bad_a = await self._ingest(docs[:half])
        b, bad_b = await self._ingest(docs[half:])
        return [*a, *b], {**bad_a, **bad_b}

    async def _read(self, source: Any, old: SourceItem | None, item: SourceItem) -> tuple[Any, list[str], str | None]:
        """Text first, permissions second: a page that was locked and then changed is seen as locked."""
        loaded, error = None, None
        if old is None or old.error or item.version != old.version or item.title != old.title:
            try:
                loaded = await source.load(item)
            except SourceError:
                raise
            except Exception as exc:  # one broken page must not stop the others. It is read again next time
                error = f"{type(exc).__name__}: {exc}"[:300]
                if old is not None:
                    item.version = old.version
        try:
            # An adapter that answers with an empty list must not make a page public
            tokens = await source.access(item) or [NOBODY]
        except SourceDenied:
            tokens = [NOBODY]
        return loaded, tokens, error

    async def _retire(self, tenant: str, kb_id: str, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            await self.store.delete_chunks_by_ids(tenant, kb_id, list(chunk_ids))
            await self.ing._retract_chunks_from_graph(tenant, list(chunk_ids))
            if self.ing._concepts_service is not None:
                await self.ing._concepts_service.reconcile_concept_sources_and_acls(tenant)

    async def _remove(self, tenant: str, cfg: ContentSourceConfig, items: Sequence[SourceItem]) -> None:
        for start in range(0, len(items), 500):
            part = items[start : start + 500]
            await self._retire(tenant, cfg.kb_id, [c for i in part for c in i.chunk_ids])
            await self.store.delete_source_items(tenant, cfg.source_id, [i.item_id for i in part])


def _for_reader(report: dict[str, Any] | None, hide: bool) -> dict[str, Any] | None:
    """Titles of restricted pages are for administrators only."""
    if report is None or not hide:
        return report
    return {k: v for k, v in report.items() if k not in {"readable_by_nobody_examples", "failed", "warnings"}}
