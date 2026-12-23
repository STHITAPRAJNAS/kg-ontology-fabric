"""
Confluence Cloud (REST v2, and v1 for groups) and Confluence Data Center.

The list of pages is read in full at every sync: it is cheap, and a page that is missing from it was
deleted, moved, archived, or hidden from this account. The text is read only when the version changed.

A page is readable when the space is readable and no page or folder above it, nor the page itself, is
restricted to others. The APIs give only the restrictions set directly on each item, so the chain is
walked here.
"""
from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from .base import NOBODY, ContentSourceConfig, Http, Loaded, Principal, Scan, SourceDenied, SourceError, SourceItem, env, readers_of_all, to_tokens
from .text import storage_to_markdown

_PLURAL = {"page": "pages", "folder": "folders", "whiteboard": "whiteboards", "database": "databases", "embed": "embeds"}


class _Confluence(ABC):
    def __init__(self, cfg: ContentSourceConfig, transport: Any = None) -> None:
        self.cfg = cfg
        self.http = Http(env(cfg.base_url_env), transport)
        self.warnings: set[str] = set()
        self.above: dict[str, tuple[str, str | None, str | None, str]] = {}  # id -> type, parent id, parent type, title
        self.names: dict[Principal, list[str]] = {}
        self._cache: dict[Any, Any] = {}
        user, token = cfg.user_env and env(cfg.user_env), env(cfg.token_env)
        value = "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode() if user else f"Bearer {token}"

        async def auth() -> dict[str, str]:
            return {"Authorization": value}

        self.http.auth = auth

    async def close(self) -> None:
        await self.http.close()

    async def _once(self, key: Any, make: Any) -> Any:
        """One request per thing and sync. A refusal is remembered as well."""
        if key not in self._cache:
            try:
                self._cache[key] = await make()
            except SourceDenied as exc:
                self._cache[key] = exc
        if isinstance(self._cache[key], SourceDenied):
            raise self._cache[key]
        return self._cache[key]

    async def scan(self, known: dict[str, SourceItem], state: dict[str, Any], full: bool) -> Scan:
        items: list[SourceItem] = []
        for key in self.cfg.spaces:
            try:
                items += await self._pages(key)
            except SourceDenied as exc:
                raise SourceError(f"Space '{key}' cannot be read ({exc}). Nothing was changed.") from exc
        for it in items:
            self.above[it.item_id] = ("page", it.parent_id, it.parent_type, it.title)
        return Scan(items, set(known) - {i.item_id for i in items})

    async def _chain(self, item: SourceItem) -> list[tuple[str, str, str]]:
        """(type, id, title) from the top down to the item. Raises SourceDenied when a step cannot be read."""
        out: list[tuple[str, str, str]] = []
        cur: str | None = item.item_id
        kind: str | None = "page"
        while cur:
            if any(cur == c[1] for c in out) or len(out) > 100:
                raise SourceDenied("the pages above form a loop")
            if cur not in self.above:
                self.above[cur] = await self._parent(kind or "page", cur)
            typ, parent, parent_type, title = self.above[cur]
            out.append((typ, cur, title))
            cur, kind = parent, parent_type
        return out[::-1]

    async def access(self, item: SourceItem) -> list[str]:
        try:
            space = await self._once(("space", item.container), lambda: self._space_readers(item.container))
            sets: list[frozenset[Principal]] = [frozenset(space)]
            for typ, cid, _ in await self._chain(item):
                limit = await self._once(("limit", cid), lambda typ=typ, cid=cid: self._restriction(typ, cid))
                if limit is not None:
                    sets.append(frozenset(limit))
        except SourceDenied as exc:
            self.warnings.add(f"The permissions of some pages could not be read ({exc}), so nobody can see those pages.")
            return [NOBODY]
        everyone = {tuple(e.split(":", 1)) for e in self.cfg.everyone if ":" in e}
        who = await self._once(
            ("who", tuple(sets)),
            lambda: readers_of_all(
                sets, everyone=everyone, warn=self.warnings.add,  # type: ignore[arg-type]
                members=lambda g: self._once(("members", g), lambda: self._members(g)),
                groups_of=lambda u: self._once(("groups", u), lambda: self._groups_of(u)),
            ),
        )
        for p in who:
            await self._name(p)
        return to_tokens(who, self.cfg.principal_map, self.names)

    async def _name(self, p: Principal) -> None:
        return None

    async def load(self, item: SourceItem) -> Loaded:
        text, meta = await self._body(item)
        chain = await self._titles(item)
        meta |= {"page_id": item.item_id, "title": item.title, "url": item.url, "space": item.container, "version": item.version, "ancestors": chain, "status": "current"}
        return Loaded(storage_to_markdown(text), {k: v for k, v in meta.items() if v not in (None, "", [])})

    async def _titles(self, item: SourceItem) -> list[str]:
        try:
            return [t for _, _, t in (await self._chain(item))[:-1] if t]
        except SourceDenied:
            return []

    @abstractmethod
    async def _pages(self, space: str) -> list[SourceItem]: ...
    @abstractmethod
    async def _parent(self, kind: str, cid: str) -> tuple[str, str | None, str | None, str]: ...
    @abstractmethod
    async def _space_readers(self, space: str) -> set[Principal]: ...
    @abstractmethod
    async def _restriction(self, kind: str, cid: str) -> set[Principal] | None: ...
    @abstractmethod
    async def _members(self, group: Principal) -> set[Principal]: ...
    @abstractmethod
    async def _groups_of(self, user: Principal) -> set[Principal]: ...
    @abstractmethod
    async def _body(self, item: SourceItem) -> tuple[str, dict[str, Any]]: ...


class ConfluenceCloud(_Confluence):
    async def _all(self, path: str, **params: Any) -> list[dict[str, Any]]:
        """Follows cursors. Only the cursor is taken from the answer, never the address."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        while True:
            data = await self.http.get(f"/wiki/api/v2{path}", params={"limit": 250, **params})
            out += data["results"]
            nxt = (data.get("_links") or {}).get("next")
            if not nxt:
                return out
            cursor = (parse_qs(urlparse(nxt).query).get("cursor") or [""])[0]
            if not cursor or cursor in seen:
                raise SourceError("Confluence gave a next page that does not move on.")
            seen.add(cursor)
            params["cursor"] = cursor

    async def _space_id(self, key: str) -> str:
        found = [s for s in await self._all("/spaces", keys=key) if s.get("key") == key]
        if not found:
            raise SourceDenied("not found, or hidden from this account")
        return str(found[0]["id"])

    async def _pages(self, space: str) -> list[SourceItem]:
        sid = await self._once(("sid", space), lambda: self._space_id(space))
        return [
            SourceItem(
                item_id=str(p["id"]), container=space, version=str(p["version"]["number"]), title=p.get("title") or "",
                parent_id=str(p["parentId"]) if p.get("parentId") else None, parent_type=p.get("parentType"),
                url=f"{self.http.base}/wiki{(p.get('_links') or {}).get('webui', '')}",
            )
            for p in await self._all(f"/spaces/{sid}/pages", status="current")
        ]

    async def _parent(self, kind: str, cid: str) -> tuple[str, str | None, str | None, str]:
        if kind not in _PLURAL:
            raise SourceDenied(f"unknown parent type '{kind}'")
        d = await self.http.get(f"/wiki/api/v2/{_PLURAL[kind]}/{quote(cid, safe='')}")
        return kind, str(d["parentId"]) if d.get("parentId") else None, d.get("parentType"), d.get("title") or ""

    async def _space_readers(self, space: str) -> set[Principal]:
        sid = await self._once(("sid", space), lambda: self._space_id(space))
        out: set[Principal] = set()
        roles: set[str] = set()
        for a in await self._all(f"/spaces/{sid}/permissions"):
            op, who = a.get("operation") or {}, a.get("principal") or {}
            if op.get("key") == "read" and op.get("targetType") == "space":
                if who.get("type") == "role":
                    roles.add(str(who["id"]))
                elif who.get("type") in {"user", "group"}:
                    out.add((who["type"], str(who["id"])))
        if roles:
            for a in await self._all(f"/spaces/{sid}/role-assignments"):
                if str(a.get("roleId")) in roles:
                    who = a["principal"]
                    kind = {"USER": "user", "GROUP": "group", "ACCESS_CLASS": "class"}.get(who["principalType"])
                    if kind:
                        out.add((kind, str(who["principalId"])))
        if not out:
            self.warnings.add(f"Nobody can read space '{space}' according to its permissions. Check that this account may see them.")
        return out

    async def _restriction(self, kind: str, cid: str) -> set[Principal] | None:
        path = f"/{_PLURAL[kind]}/{quote(cid, safe='')}"
        state = (await self.http.get(f"/wiki/api/v2{path}/restriction-state")).get("state")
        if state in {"OPEN", "EDIT_RESTRICTED"}:
            return None  # entries of an open page stay stored, and do nothing
        if state != "VIEW_RESTRICTED":
            raise SourceDenied(f"unknown restriction '{state}'")
        # Who may edit a restricted page may also view it
        return {
            (a["principal"]["principalType"].lower(), str(a["principal"]["principalId"]))
            for a in await self._all(f"{path}/permissions")
            if a.get("operation") in {"read", "update"} and a["principal"]["principalType"].lower() in {"user", "group"}
        }

    async def _v1(self, path: str, **params: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while True:
            data = await self.http.get(f"/wiki/rest/api{path}", params={**params, "start": len(out), "limit": 200})
            out += data["results"]
            if not data["results"] or not (data.get("_links") or {}).get("next"):
                return out

    async def _members(self, group: Principal) -> set[Principal]:
        out = set()
        for m in await self._v1(f"/group/{quote(group[1], safe='')}/membersByGroupId"):
            p = ("user", str(m["accountId"]))
            out.add(p)
            if m.get("email"):
                self.names.setdefault(p, [m["email"]])
        return out

    async def _groups_of(self, user: Principal) -> set[Principal]:
        return {("group", str(g["id"])) for g in await self._v1("/user/memberof", accountId=user[1])}

    async def _name(self, p: Principal) -> None:
        if p in self.names or p[0] not in {"user", "group"} or (p[0] == "group" and self.cfg.group_tokens == "id"):
            return
        try:
            if p[0] == "user":
                email = (await self.http.get("/wiki/rest/api/user", params={"accountId": p[1]})).get("email")
                self.names[p] = [email] if email else []
            else:
                name = (await self.http.get("/wiki/rest/api/group/by-id", params={"id": p[1]})).get("name")
                self.names[p] = [name] if name else []
        except SourceDenied:
            self.names[p] = []
        if not self.names[p]:
            self.warnings.add(f"Some {p[0]}s have no visible {'email' if p[0] == 'user' else 'name'}, so callers match them only by Atlassian id.")

    async def _body(self, item: SourceItem) -> tuple[str, dict[str, Any]]:
        d = await self.http.get(f"/wiki/api/v2/pages/{item.item_id}", params={"body-format": "storage", "include-labels": "true"})
        item.version = str(d["version"]["number"])  # it may have changed since the list was read
        labels = [x["name"] for x in ((d.get("labels") or {}).get("results") or [])]
        return d["body"]["storage"]["value"], {"labels": labels, "author": d.get("authorId"), "updated_at": d["version"].get("createdAt")}


class ConfluenceDataCenter(_Confluence):
    """Users and groups are known by name here, so tokens are `user:<username>` and `group:<name>`."""

    async def _all(self, path: str, **params: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while True:
            data = await self.http.get(f"/rest/api{path}", params={"limit": 100, **params, "start": len(out)})
            out += data["results"]
            if not data["results"] or not (data.get("_links") or {}).get("next"):
                return out

    async def _pages(self, space: str) -> list[SourceItem]:
        out = []
        for p in await self._all("/content", spaceKey=space, type="page", status="current", expand="version,ancestors"):
            up = p.get("ancestors") or []
            for n, a in enumerate(up):
                self.above.setdefault(str(a["id"]), ("page", str(up[n - 1]["id"]) if n else None, "page" if n else None, a.get("title") or ""))
            out.append(
                SourceItem(
                    item_id=str(p["id"]), container=space, version=str(p["version"]["number"]), title=p.get("title") or "",
                    parent_id=str(up[-1]["id"]) if up else None, parent_type="page" if up else None,
                    url=f"{self.http.base}{(p.get('_links') or {}).get('webui', '')}",
                )
            )
        return out

    async def _parent(self, kind: str, cid: str) -> tuple[str, str | None, str | None, str]:
        d = await self.http.get(f"/rest/api/content/{quote(cid, safe='')}", params={"expand": "ancestors"})
        up = d.get("ancestors") or []
        return "page", str(up[-1]["id"]) if up else None, "page" if up else None, d.get("title") or ""

    async def _space_readers(self, space: str) -> set[Principal]:
        data = await self.http.get(f"/rest/api/space/{quote(space, safe='')}/permissions")
        out: set[Principal] = set()
        for a in data if isinstance(data, list) else data.get("results", []):
            op, who = a.get("operation") or {}, a.get("subject") or {}
            if op.get("operationKey") != "read" or op.get("targetType") != "space":
                continue
            kind = str(who.get("type") or "").lower()
            if kind == "group" and (who.get("name") or who.get("displayName")):
                out.add(("group", (who.get("name") or who["displayName"]).lower()))
            elif kind in {"user", "known"}:
                if who.get("username"):
                    out.add(("user", who["username"].lower()))
                else:  # display names are not unique
                    self.warnings.add("Some people in the space permissions have no username, so they get no access.")
            elif kind == "anonymous" or not who:
                out.add(("class", "anonymous"))
        if not out:
            self.warnings.add(f"Nobody can read space '{space}' according to its permissions. Check that this account may see them.")
        return out

    async def _restriction(self, kind: str, cid: str) -> set[Principal] | None:
        d = await self.http.get(
            f"/rest/api/content/{quote(cid, safe='')}/restriction/byOperation/read", params={"expand": "restrictions.user,restrictions.group"}
        )
        r = d["restrictions"]
        for side in ("user", "group"):
            if r[side].get("size", 0) > len(r[side]["results"]) or (r[side].get("_links") or {}).get("next"):
                raise SourceDenied("a restriction has more names than one answer holds")
        who = {("user", u["username"].lower()) for u in r["user"]["results"] if u.get("username")}
        who |= {("group", g["name"].lower()) for g in r["group"]["results"]}
        return who if who or r["user"]["results"] else None

    async def _members(self, group: Principal) -> set[Principal]:
        return {("user", m["username"].lower()) for m in await self._all(f"/group/{quote(group[1], safe='')}/member") if m.get("username")}

    async def _groups_of(self, user: Principal) -> set[Principal]:
        return {("group", g["name"].lower()) for g in await self._all("/user/memberof", username=user[1])}

    async def _body(self, item: SourceItem) -> tuple[str, dict[str, Any]]:
        d = await self.http.get(f"/rest/api/content/{item.item_id}", params={"expand": "body.storage,version,metadata.labels"})
        item.version = str(d["version"]["number"])
        by = d["version"].get("by") or {}
        labels = [x["name"] for x in (((d.get("metadata") or {}).get("labels") or {}).get("results") or [])]
        return d["body"]["storage"]["value"], {"labels": labels, "author": by.get("username"), "updated_at": d["version"].get("when")}
