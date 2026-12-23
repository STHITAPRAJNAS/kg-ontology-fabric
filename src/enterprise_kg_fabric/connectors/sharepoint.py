"""
SharePoint document libraries through Microsoft Graph.

Changes come from `delta`. Its hints about changed permissions are not complete, so permissions are read
again for each file when they are older than `permission_refresh_minutes`, and once a day everything is
compared. Graph's list of permissions for a file already includes inherited ones.

SharePoint groups ("Site Members") have ids that are only unique in their site, and Graph does not list
their members. Name them in `principal_map`; without that, their members see nothing.
"""
from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from ..multimodal_ingestor import MultimodalDocumentIngestor
from .base import NOBODY, ContentSourceConfig, Http, Loaded, Principal, Scan, SourceDenied, SourceError, SourceItem, env, to_tokens
from .text import docx_to_markdown

_LOGIN = {
    "graph.microsoft.com": "https://login.microsoftonline.com",
    "graph.microsoft.us": "https://login.microsoftonline.us",
    "dod-graph.microsoft.us": "https://login.microsoftonline.us",
    "microsoftgraph.chinacloudapi.cn": "https://login.chinacloudapi.cn",
}
_TEXT = {".md", ".txt", ".html", ".htm", ".csv", ".tsv"}
_DOCLING = {".pdf", ".pptx", ".xlsx"}


class SharePoint:
    def __init__(self, cfg: ContentSourceConfig, transport: Any = None) -> None:
        self.cfg = cfg
        self.http = Http(env(cfg.base_url_env) if cfg.base_url_env else "https://graph.microsoft.com", transport)
        if self.http.host not in _LOGIN:
            raise ValueError(f"'{self.http.host}' is not a Microsoft Graph address.")
        self.tenant, self.client_id, self.secret = env(cfg.azure_tenant_env), env(cfg.client_id_env), env(cfg.client_secret_env)
        self.warnings: set[str] = set()
        self._token, self._until = "", 0.0
        self.http.auth = self._auth

    async def close(self) -> None:
        await self.http.close()

    async def _auth(self) -> dict[str, str]:
        if time.monotonic() >= self._until:
            r = await self.http.request(
                "POST", f"{_LOGIN[self.http.host]}/{quote(self.tenant, safe='')}/oauth2/v2.0/token", signed=False,
                data={
                    "grant_type": "client_credentials", "client_id": self.client_id, "client_secret": self.secret,
                    "scope": f"https://{self.http.host}/.default",
                },
            )
            if r.status_code != 200:
                raise SourceError(f"Microsoft did not accept the app's credentials (HTTP {r.status_code}).")
            d = r.json()
            self._token, self._until = d["access_token"], time.monotonic() + max(60, int(d.get("expires_in", 3600)) - 300)
        return {"Authorization": f"Bearer {self._token}"}

    async def _all(self, url: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while url:
            d = await self.http.get(url)
            out += d["value"]
            url = d.get("@odata.nextLink", "")
        return out

    async def scan(self, known: dict[str, SourceItem], state: dict[str, Any], full: bool) -> Scan:
        site = quote(self.cfg.site_id or "", safe=",.")
        try:
            drives = await self._all(f"/v1.0/sites/{site}/drives?$select=id,name")
        except SourceDenied as exc:
            raise SourceError(f"The SharePoint site cannot be read ({exc}). Nothing was changed.") from exc
        wanted = {n.lower() for n in self.cfg.libraries}
        missing = wanted - {d["name"].lower() for d in drives}
        if missing:
            raise SourceError(f"These libraries do not exist or are hidden: {sorted(missing)}. Nothing was changed.")
        drives = [d for d in drives if not wanted or d["name"].lower() in wanted]
        links = dict(state.get("delta") or {})
        items: list[SourceItem] = []
        deleted = {i for i, it in known.items() if it.container not in {d["id"] for d in drives}}
        new_links: dict[str, str] = {}
        for d in drives:
            start = None if full else links.get(d["id"])
            files, gone, link, complete = await self._changes(d["id"], start)
            here = {i for i, it in known.items() if it.container == d["id"]}
            items += files.values()
            deleted |= here - set(files) if complete else (gone & here) | {i for i in here if known[i].parent_id in gone and i not in files}
            new_links[d["id"]] = link
        return Scan(items, deleted, {"delta": new_links})

    async def _changes(self, drive: str, link: str | None) -> tuple[dict[str, SourceItem], set[str], str, bool]:
        first = f"/v1.0/drives/{quote(drive, safe='')}/root/delta"
        url, complete = link or first, link is None
        files: dict[str, SourceItem] = {}
        gone: set[str] = set()
        while True:
            r = await self.http.request("GET", url, headers={"Prefer": "deltashowremovedasdeleted"})
            if r.status_code == 410 and not complete:
                # The bookmark is too old: list everything again
                url, complete, files, gone = first, True, {}, set()
                continue
            if r.status_code != 200:
                raise SourceError(f"A SharePoint library answered HTTP {r.status_code}. Nothing was changed.")
            d = r.json()
            for x in d["value"]:
                iid = f"{drive}/{x['id']}"
                parent = x.get("parentReference") or {}
                if "deleted" in x:
                    gone.add(iid)
                    files.pop(iid, None)
                elif "file" in x:
                    gone.discard(iid)
                    files[iid] = SourceItem(
                        item_id=iid, container=drive, parent_id=f"{drive}/{parent['id']}" if parent.get("id") else None, version=x.get("cTag") or x.get("eTag") or "",
                        title=x["name"], url=x.get("webUrl") or "",
                        extra={
                            "size": x.get("size") or 0, "updated_at": x.get("lastModifiedDateTime"),
                            "author": (((x.get("lastModifiedBy") or {}).get("user") or {}).get("displayName")),
                            "folder": (parent.get("path") or "").partition("root:")[2].strip("/"),
                        },
                    )
            if d.get("@odata.nextLink"):
                url = d["@odata.nextLink"]
            elif d.get("@odata.deltaLink"):
                return files, gone, d["@odata.deltaLink"], complete
            else:
                raise SourceError("SharePoint ended its list without a bookmark for the next sync.")

    def _path(self, item: SourceItem) -> str:
        drive, _, iid = item.item_id.rpartition("/")
        return f"/v1.0/drives/{quote(drive, safe='')}/items/{quote(iid, safe='')}"

    async def access(self, item: SourceItem) -> list[str]:
        try:
            perms = await self._all(f"{self._path(item)}/permissions")
        except SourceDenied as exc:
            self.warnings.add(f"The permissions of some files could not be read ({exc}), so nobody can see those files.")
            return [NOBODY]
        who: set[Principal] = set()
        names: dict[Principal, list[str]] = {}
        for p in perms:
            if not {"read", "write", "owner"} & set(p.get("roles") or []) or _expired(p.get("expirationDateTime")) or p.get("hasPassword"):
                continue
            link = p.get("link")
            if link:
                # A link for everyone lets in who has the link. That does not make the file findable.
                scope = link.get("scope")
                if scope in {"anonymous", "organization"}:
                    if f"link:{scope}" in self.cfg.principal_map:
                        who.add(("link", scope))
                    continue
                if scope != "users":
                    continue
            for one in (p.get("grantedToIdentitiesV2") or []) if link else [p.get("grantedToV2") or {}]:
                self._identity(one, who, names)
        return to_tokens(who, self.cfg.principal_map, names)

    def _identity(self, one: dict[str, Any], who: set[Principal], names: dict[Principal, list[str]]) -> None:
        login = str((one.get("siteUser") or {}).get("loginName") or "")
        if (one.get("group") or {}).get("id"):
            who.add(("group", one["group"]["id"]))
        elif (one.get("user") or {}).get("id"):
            p = ("user", one["user"]["id"])
            who.add(p)
            mail = one["user"].get("email") or (login.rpartition("|")[2] if login.startswith("i:0#.f|membership|") else "")
            names[p] = [mail] if mail else []
        elif (one.get("siteGroup") or {}).get("id"):
            gid = str(one["siteGroup"]["id"])
            if f"sitegroup:{gid}" in {k.lower() for k in self.cfg.principal_map}:
                who.add(("sitegroup", gid))
            else:
                who.add(("sitegroup", f"{self.cfg.site_id}:{gid}"))
                self.warnings.add(
                    f"SharePoint group '{one['siteGroup'].get('displayName') or gid}' is not in principal_map, so its members "
                    f"see nothing. Add 'sitegroup:{gid}' with the matching group tokens."
                )
        elif login.startswith(("c:0t.c|tenant|", "c:0o.c|federateddirectoryclaimprovider|")) and not login.endswith("_o"):
            who.add(("group", login.rpartition("|")[2]))
        elif "spo-grid-all-users" in login:
            who.add(("class", "everyone-except-external"))

    async def load(self, item: SourceItem) -> Loaded:
        suffix = Path(item.title).suffix.lower()
        meta = {
            "page_id": item.item_id, "title": item.title, "url": item.url, "version": item.version, "updated_at": item.extra.get("updated_at"),
            "author": item.extra.get("author"), "ancestors": [f for f in item.extra.get("folder", "").split("/") if f],
        }
        meta = {k: v for k, v in meta.items() if v not in (None, "", [])}
        if suffix not in _TEXT | _DOCLING | {".docx"}:
            return Loaded("", meta, skipped=f"file type {suffix or 'unknown'}")
        if suffix in _DOCLING and not MultimodalDocumentIngestor.docling_available():
            return Loaded("", meta, skipped=f"{suffix} needs docling")
        limit = self.cfg.max_file_mb * 1_000_000
        if item.extra.get("size", 0) > limit:
            return Loaded("", meta, skipped="too large")
        r = await self.http.request("GET", f"{self._path(item)}/content", max_bytes=limit)
        if r.status_code in {301, 302, 303, 307, 308}:
            # The address is already signed. The app's token must not go there.
            where = r.headers.get("location", "")
            if urlparse(where).scheme != "https":
                raise SourceError("SharePoint sent the download to an address without https.")
            r = await self.http.request("GET", where, signed=False, max_bytes=limit)
        if r.status_code in {403, 404}:
            raise SourceDenied(f"HTTP {r.status_code}")
        if r.status_code != 200:
            raise SourceError(f"A download answered HTTP {r.status_code}.")
        if suffix == ".docx":
            return Loaded(docx_to_markdown(r.content), meta)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"file{suffix}"
            path.write_bytes(r.content)
            doc = MultimodalDocumentIngestor.parse_file_to_raw_document(path, doc_id="x", kb_id="x")
        return Loaded(doc.content, {**doc.metadata, **meta})


def _expired(raw: str | None) -> bool:
    if not raw or raw.startswith("0001-"):
        return False
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")) <= datetime.now(timezone.utc)
    except ValueError:
        return True
