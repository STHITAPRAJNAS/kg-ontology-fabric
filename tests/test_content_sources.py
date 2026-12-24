"""Confluence and SharePoint sources against simulated servers: text, edits, removals and who may read."""
from __future__ import annotations

import asyncio
import io
import json
import zipfile
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthPrincipal, principal_tokens, reset_current_principal, set_current_principal
from enterprise_kg_fabric.connectors import ContentSourceConfig, SourceError
from enterprise_kg_fabric.connectors.base import NOBODY, Http, SourceDenied, readers_of_all, to_tokens
from enterprise_kg_fabric.connectors.text import docx_to_markdown, storage_to_markdown
from enterprise_kg_fabric.models import SyncJobStatus
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

T = "t1"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {
        "URL": "https://acme.atlassian.net", "DC": "https://wiki.acme.com/confluence", "USER": "bot@acme.com", "TOKEN": "s3cret",
        "AZ": "tid", "CID": "cid", "SEC": "app-secret",
    }.items():
        monkeypatch.setenv(f"KG_FABRIC_CONN_{k}", v)


class Cloud:
    """A small Confluence Cloud: pages, folders, restrictions, groups, two results per page of an answer."""

    def __init__(self) -> None:
        self.pages: dict[str, dict[str, Any]] = {}
        self.folders: dict[str, dict[str, Any]] = {}
        self.limits: dict[str, tuple[str, list[tuple[str, str, str]]]] = {}  # id -> state, (operation, type, id)
        self.space: list[dict[str, Any]] = [{"principal": {"type": "group", "id": "staff"}, "operation": {"key": "read", "targetType": "space"}}]
        self.roles: list[dict[str, Any]] = []
        self.groups: dict[str, list[str]] = {"staff": ["ann", "bob"], "risk": ["ann", "zoe"]}
        self.fail: dict[str, list[int]] = {}
        self.calls: list[str] = []
        self.page_size = 2

    def page(self, pid: str, text: str, title: str | None = None, parent: str | None = None, kind: str = "page") -> None:
        v = self.pages.get(pid, {}).get("v", 0) + 1
        self.pages[pid] = {"v": v, "text": text, "title": title or f"Page {pid}", "parent": parent, "kind": kind if parent else None}

    def _list(self, rows: list[Any], q: dict[str, list[str]], path: str) -> httpx.Response:
        at = int(q.get("cursor", ["0"])[0])
        end = at + self.page_size
        links = {"next": f"{path}?limit=250&cursor={end}"} if end < len(rows) else {}
        return httpx.Response(200, json={"results": rows[at:end], "_links": links})

    def __call__(self, r: httpx.Request) -> httpx.Response:
        path, q = r.url.path, parse_qs(urlparse(str(r.url)).query)
        self.calls.append(path)
        assert r.headers["authorization"].startswith("Basic ")
        for part, codes in self.fail.items():
            if part in path and codes:
                return httpx.Response(codes.pop(0), headers={"retry-after": "7"})
        s = path.removeprefix("/wiki").strip("/").split("/")
        if s[:3] == ["rest", "api", "group"]:
            return httpx.Response(200, json={"results": [{"accountId": u, "email": f"{u}@acme.com"} for u in self.groups[s[3]]]})
        if s[:4] == ["rest", "api", "user", "memberof"]:
            return httpx.Response(200, json={"results": [{"id": g} for g, m in self.groups.items() if q["accountId"][0] in m]})
        if s[:3] == ["rest", "api", "user"]:
            return httpx.Response(200, json={"email": f"{q['accountId'][0]}@acme.com"})
        s = s[2:]
        if s == ["spaces"]:
            return self._list([{"id": "9", "key": "PAY"}] if q["keys"] == ["PAY"] else [], q, path)
        if s[0] == "spaces":
            if s[2] == "pages":
                assert q["status"] == ["current"]
                rows = [
                    {"id": i, "title": p["title"], "parentId": p["parent"], "parentType": p["kind"], "version": {"number": p["v"]}, "_links": {"webui": f"/x/{i}"}}
                    for i, p in self.pages.items()
                ]
                return self._list(rows, q, path)
            return self._list(self.space if s[2] == "permissions" else self.roles, q, path)
        if len(s) == 3 and s[2] == "restriction-state":
            return httpx.Response(200, json={"state": self.limits.get(s[1], ("OPEN", []))[0]})
        if len(s) == 3 and s[2] == "permissions":
            rows = [{"operation": o, "principal": {"principalType": t, "principalId": i}} for o, t, i in self.limits.get(s[1], ("", []))[1]]
            return self._list(rows, q, path)
        if s[0] == "folders":
            f = self.folders.get(s[1])
            return httpx.Response(200, json={"parentId": f["parent"], "parentType": f["kind"], "title": "F"}) if f else httpx.Response(404)
        p = self.pages.get(s[1])
        if p is None:
            return httpx.Response(404)
        return httpx.Response(200, json={"version": {"number": p["v"], "createdAt": "2026-12-01T00:00:00Z"}, "body": {"storage": {"value": p["text"]}}, "labels": {"results": [{"name": "pay"}]}, "authorId": "ann"})


def _cfg(**kw: Any) -> ContentSourceConfig:
    base = {
        "source_id": "wiki", "tenant_id": T, "kind": "confluence_cloud", "kb_id": "kb", "spaces": ["PAY"],
        "base_url_env": "KG_FABRIC_CONN_URL", "user_env": "KG_FABRIC_CONN_USER", "token_env": "KG_FABRIC_CONN_TOKEN",
    }
    return ContentSourceConfig(**{**base, **kw})


async def _svc(server: Any, cfg: ContentSourceConfig) -> EnterpriseKGOntologyService:
    s = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    s.sources.transport = httpx.MockTransport(server)
    await s.sources.register(cfg)
    return s


async def _acl(s: EnterpriseKGOntologyService) -> dict[str, list[str]]:
    """Page id -> the readers on its chunks, as the search uses them."""
    out: dict[str, list[str]] = {}
    for c in await s.vector_store.fetch_kb_chunks("kb", tenant_id=T):
        assert out.setdefault(c.metadata["page_id"], c.acl_groups) == c.acl_groups
    return out


async def _texts(s: EnterpriseKGOntologyService) -> str:
    return "\n".join(c.text for c in await s.vector_store.fetch_kb_chunks("kb", tenant_id=T))


# ---- who may read ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_page_is_readable_only_by_those_who_pass_the_space_and_every_restriction_above() -> None:
    w = Cloud()
    w.folders["f1"] = {"parent": None, "kind": None}
    w.page("1", "<p>open page</p>")
    w.page("2", "<p>risk only</p>")
    w.page("3", "<p>child of risk only</p>", parent="2")
    w.page("4", "<p>inside a restricted folder</p>", parent="f1", kind="folder")
    w.page("5", "<p>leftover entries do nothing</p>")
    w.page("6", "<p>only editing is restricted</p>")
    w.page("7", "<p>limited to somebody who cannot open the space</p>")
    w.limits = {
        "2": ("VIEW_RESTRICTED", [("read", "group", "risk")]),
        "3": ("VIEW_RESTRICTED", [("update", "user", "ann"), ("read", "user", "bob")]),
        "f1": ("VIEW_RESTRICTED", [("read", "user", "bob")]),
        "5": ("OPEN", [("read", "user", "zoe")]),
        "6": ("EDIT_RESTRICTED", [("update", "user", "zoe")]),
        "7": ("VIEW_RESTRICTED", [("read", "user", "zoe")]),
    }
    s = await _svc(w, _cfg())
    rep = await s.sources.sync(T, "wiki")
    acl = await _acl(s)
    assert rep["added"] == 7 and rep["status"] == "ok"
    assert acl["1"] == acl["5"] == acl["6"] == ["group:staff"]
    assert acl["2"] == acl["3"] == ["user:ann", "user:ann@acme.com"]  # zoe is in risk but not in staff; bob not in risk
    assert acl["4"] == ["user:bob", "user:bob@acme.com"]
    assert acl["7"] == [NOBODY]
    assert rep["readable_by_nobody"] == 1

    async def found(*groups: str) -> set[str]:
        return await _search(s, list(groups))

    assert await found("group:staff") == {"1", "5", "6"}
    assert await found("user:bob") == {"4"}
    assert await found("user:zoe", "group:risk") == set()


async def _search(s: EnterpriseKGOntologyService, groups: list[str]) -> set[str]:
    hits = await s.vector_store.hybrid_search_chunks(T, "page", [0.1] * 64, top_k=50, kb_filter=["kb"], caller_acl_groups=groups)
    return {h.doc_id.removeprefix("wiki-") for h in hits}


@pytest.mark.asyncio
async def test_unknown_permissions_mean_nobody() -> None:
    w = Cloud()
    w.page("1", "<p>under a folder this account cannot see</p>", parent="gone", kind="folder")
    w.page("2", "<p>a kind of restriction this code does not know</p>")
    w.page("3", "<p>refused</p>")
    w.page("4", "<p>fine</p>")
    w.limits = {"2": ("SECRET_NEW_STATE", [])}
    w.fail = {"/pages/3/restriction-state": [403] * 9}
    s = await _svc(w, _cfg())
    rep = await s.sources.sync(T, "wiki")
    assert await _acl(s) == {"1": [NOBODY], "2": [NOBODY], "3": [NOBODY], "4": ["group:staff"]}
    assert rep["readable_by_nobody"] == 3 and rep["warnings"]
    w.space = []
    await s.sources.sync(T, "wiki")
    assert (await _acl(s))["4"] == [NOBODY]


@pytest.mark.asyncio
async def test_roles_and_the_principal_map() -> None:
    w = Cloud()
    w.page("1", "<p>open</p>")
    w.page("2", "<p>limited</p>")
    w.limits["2"] = ("VIEW_RESTRICTED", [("read", "user", "zoe")])
    w.space = [{"principal": {"type": "role", "id": "r1"}, "operation": {"key": "read", "targetType": "space"}}]
    w.roles = [
        {"roleId": "r1", "principal": {"principalType": "ACCESS_CLASS", "principalId": "all-licensed-users"}},
        {"roleId": "r2", "principal": {"principalType": "GROUP", "principalId": "guests"}},
    ]
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    assert await _acl(s) == {"1": ["class:all-licensed-users"], "2": [NOBODY]}
    await s.sources.register(_cfg(everyone=["class:all-licensed-users"], principal_map={"class:all-licensed-users": ["group:Everyone"], "user:zoe": ["user:Z1"]}))
    await s.sources.sync(T, "wiki")
    assert await _acl(s) == {"1": ["group:everyone"], "2": ["user:z1"]}


@pytest.mark.asyncio
async def test_a_failed_lookup_removes_readers_and_never_adds_any() -> None:
    async def refuse(_: Any) -> set[Any]:
        raise SourceDenied("no")

    async def bob(_: Any) -> set[Any]:
        return {("user", "bob")}

    async def none(_: Any) -> set[Any]:
        return set()

    said: list[str] = []
    a, b, u = ("group", "a"), ("group", "b"), ("user", "bob")
    kw = {"everyone": set(), "warn": said.append}
    assert await readers_of_all([{a, b}, {b, ("group", "c")}], members=refuse, groups_of=refuse, **kw) == {b}
    assert await readers_of_all([{a}, {u}], members=refuse, groups_of=refuse, **kw) == set()
    assert await readers_of_all([{a}, {b}], members=bob, groups_of=none, **kw) == set()
    assert await readers_of_all([{a, u}, {b}], members=bob, groups_of=none, **kw) == {u}
    assert await readers_of_all([{a}, set()], members=bob, groups_of=bob, **kw) == set()
    assert said and to_tokens(set(), {}) == [NOBODY]


# ---- changes ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edits_removals_and_permission_changes_arrive() -> None:
    w = Cloud()
    long = "".join(f"<p>paragraph {n} " + "word " * 120 + "</p>" for n in range(12))
    w.page("1", long + "<p>oldfact</p>")
    w.page("2", "<p>second</p>")
    w.page("3", "<p>third</p>")
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    before = len(await s.vector_store.fetch_kb_chunks("kb", tenant_id=T))
    w.calls.clear()
    rep = await s.sources.sync(T, "wiki")
    assert (rep["added"], rep["updated"], rep["removed"], rep["permissions_checked"]) == (0, 0, 0, 3)
    assert not [c for c in w.calls if c.endswith(("/pages/1", "/pages/2"))]  # no text is read twice

    w.page("1", "<p>newfact</p>")
    del w.pages["2"]
    w.limits["3"] = ("VIEW_RESTRICTED", [("read", "user", "ann")])  # does not change the page's version
    rep = await s.sources.sync(T, "wiki")
    assert (rep["updated"], rep["removed"], rep["permissions_changed"]) == (1, 1, 1)
    text = await _texts(s)
    assert "newfact" in text and "oldfact" not in text and "second" not in text and "paragraph 11" not in text
    assert len(await s.vector_store.fetch_kb_chunks("kb", tenant_id=T)) == 2 < before
    assert (await _acl(s))["3"] == ["user:ann", "user:ann@acme.com"]


@pytest.mark.asyncio
async def test_old_text_never_becomes_visible_to_new_readers() -> None:
    w = Cloud()
    w.page("1", "<p>secret merger plan</p>")
    w.limits["1"] = ("VIEW_RESTRICTED", [("read", "user", "ann")])
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    seen: list[str] = []
    real = s.ingestion._apply_acl_grants

    async def watch(tenant: str, grants: Any, refresh: bool = False) -> Any:
        seen.append(await _texts(s))
        return await real(tenant, grants, refresh)

    s.ingestion._apply_acl_grants = watch  # type: ignore[method-assign]
    # The author cleans the page and opens it. This time the new text cannot be read.
    w.page("1", "<p>public summary</p>")
    del w.limits["1"]
    bad = w.pages["1"].pop("text")
    rep = await s.sources.sync(T, "wiki")
    assert rep["failed_count"] == 1 and rep["status"] == "partial"
    assert "secret" not in await _texts(s) and not seen
    w.pages["1"]["text"] = bad
    rep = await s.sources.sync(T, "wiki")
    assert rep["failed_count"] == 0 and "public summary" in await _texts(s)
    assert await _acl(s) == {"1": ["group:staff"]}


@pytest.mark.asyncio
async def test_a_broken_source_or_a_mass_removal_changes_nothing() -> None:
    w = Cloud()
    for n in range(10):
        w.page(str(n), f"<p>text {n}</p>")
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    for codes, words in (([401], "credentials"), ([404], "not")):
        w.fail = {"/spaces/9/pages": list(codes)}
        with pytest.raises(SourceError, match=words):
            await s.sources.sync(T, "wiki")
    assert (await s.sources.list(T))[0]["last_error"]
    kept, w.pages = w.pages, {}
    rep = await s.sources.sync(T, "wiki")
    assert rep["removals_held"] == 10 and rep["removed"] == 0 and rep["status"] == "partial" and "allow_large_delete" in rep["warnings"][0]
    assert len(await _acl(s)) == 10
    w.pages = kept
    assert (await s.sources.sync(T, "wiki"))["status"] == "ok"
    w.pages = {}
    assert (await s.sources.sync(T, "wiki", allow_large_delete=True))["removed"] == 10
    assert await _acl(s) == {}


@pytest.mark.asyncio
async def test_facts_of_a_removed_page_leave_the_graph() -> None:
    w = Cloud()
    w.page("1", "<table><tr><th>System</th><th>Owner</th></tr><tr><td>Ledger</td><td>Payments Team</td></tr></table><p>" + "The Ledger is owned by the Payments Team. " * 12 + "</p>")
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    await s.build_or_update_knowledge_graph(tenant_id=T)
    assert await s.graph_store.count_entities(T) > 0
    del w.pages["1"]
    await s.sources.sync(T, "wiki")
    assert await s.graph_store.count_entities(T) == 0


@pytest.mark.asyncio
async def test_old_facts_are_not_shown_to_the_readers_of_the_new_text() -> None:
    w = Cloud()
    w.page("1", "<table><tr><th>System</th><th>Owner</th></tr><tr><td>Ledger</td><td>Payments Team</td></tr></table><p>" + "The Ledger is owned by the Payments Team. " * 12 + "</p>")
    w.limits["1"] = ("VIEW_RESTRICTED", [("read", "user", "ann")])
    s = await _svc(w, _cfg())
    await s.sources.sync(T, "wiki")
    await s.build_or_update_knowledge_graph(tenant_id=T)
    assert await s.graph_store.count_entities(T) > 0
    w.page("1", "<p>Nothing to see here.</p>")
    del w.limits["1"]
    await s.sources.sync(T, "wiki")  # and no build yet
    assert await s.graph_store.count_entities(T) == 0 and await _acl(s) == {"1": ["group:staff"]}


@pytest.mark.asyncio
async def test_a_page_that_failed_is_read_again_even_when_nothing_is_due() -> None:
    w = Cloud()
    w.page("1", "<p>first</p>")
    text = w.pages["1"].pop("text")
    s = await _svc(w, _cfg(permission_refresh_minutes=999))
    assert (await s.sources.sync(T, "wiki"))["failed_count"] == 1
    w.pages["1"]["text"] = text
    await s.sources.sync(T, "wiki")
    assert "first" in await _texts(s)
    assert (await s.sources.sync(T, "wiki"))["permissions_checked"] == 0


@pytest.mark.asyncio
async def test_the_client_waits_when_told_and_keeps_credentials_at_home() -> None:
    slept: list[float] = []

    async def sleep(sec: float) -> None:
        slept.append(sec)

    answers = [httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503), httpx.Response(200, json={"ok": 1})]
    h = Http("https://a.test", httpx.MockTransport(lambda r: answers.pop(0)), sleep=sleep)
    assert await h.get("/x") == {"ok": 1} and slept == [7.0, 2.0]
    with pytest.raises(SourceError, match="Refused"):
        await h.get("https://evil.test/x")
    with pytest.raises(SourceError, match="Refused"):
        await h.get("http://a.test/x")
    for bad in ("http://a.test", "https://u:p@a.test", "file:///etc"):
        with pytest.raises(ValueError):
            Http(bad)


# ---- Data Center -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_data_center() -> None:
    limits: dict[str, dict[str, list[str]]] = {"1": {"user": ["Ann"], "group": []}}

    def server(r: httpx.Request) -> httpx.Response:
        assert r.headers["authorization"] == "Bearer s3cret"
        path, q = r.url.path.removeprefix("/confluence/rest/api"), dict(r.url.params)
        if path == "/content":
            rows = [
                {"id": "1", "title": "Top", "version": {"number": 1}, "ancestors": []},
                {"id": "2", "title": "Child", "version": {"number": 1}, "ancestors": [{"id": "1", "title": "Top"}]},
                {"id": "3", "title": "Other", "version": {"number": 1}, "ancestors": []},
            ]
            at = int(q["start"])
            return httpx.Response(200, json={"results": rows[at : at + 2], "_links": {"next": "x"} if at == 0 else {}})
        if path == "/space/PAY/permissions":
            return httpx.Response(200, json=[{"operation": {"operationKey": "read", "targetType": "space"}, "subject": {"type": "group", "displayName": "Staff"}}])
        if path.endswith("/restriction/byOperation/read"):
            lim = limits.get(path.split("/")[2], {"user": [], "group": []})
            return httpx.Response(200, json={"restrictions": {"user": {"results": [{"username": u} for u in lim["user"]], "size": len(lim["user"])}, "group": {"results": [{"name": g} for g in lim["group"]], "size": len(lim["group"])}}})
        if path == "/user/memberof":
            return httpx.Response(200, json={"results": [{"name": "staff"}] if q["username"] == "ann" else []})
        return httpx.Response(200, json={"version": {"number": 1, "by": {"username": "ann"}}, "body": {"storage": {"value": f"<p>body {path}</p>"}}, "metadata": {"labels": {"results": []}}})

    s = await _svc(server, _cfg(kind="confluence_dc", base_url_env="KG_FABRIC_CONN_DC", user_env=None))
    await s.sources.sync(T, "wiki")
    assert await _acl(s) == {"1": ["user:ann"], "2": ["user:ann"], "3": ["group:staff"]}
    child = next(c for c in await s.vector_store.fetch_kb_chunks("kb", tenant_id=T) if c.metadata["page_id"] == "2")
    assert child.metadata["ancestors"] == ["Top"]


# ---- SharePoint --------------------------------------------------------------------


def _docx(*paras: str) -> bytes:
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paras)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f"<w:document {ns}><w:body>{body}</w:body></w:document>")
    return buf.getvalue()


class Share:
    def __init__(self) -> None:
        self.files: dict[str, tuple[str, bytes, int]] = {}
        self.perms: dict[str, list[dict[str, Any]]] = {}
        self.log: list[tuple[int, dict[str, Any]]] = []
        self.clock = 0
        self.expired = False
        self.tokens = 0

    def put(self, iid: str, name: str, data: bytes) -> None:
        self.clock += 1
        self.files[iid] = (name, data, self.clock)
        self.log.append((self.clock, {"id": iid, "name": name, "file": {}, "cTag": f"c{self.clock}", "size": len(data), "webUrl": f"https://acme.sharepoint.com/{name}", "parentReference": {"id": "root", "path": "/drives/d1/root:/Ops/Runbooks"}}))

    def drop(self, iid: str) -> None:
        self.clock += 1
        del self.files[iid]
        self.log = [e for e in self.log if e[1]["id"] != iid] + [(self.clock, {"id": iid, "deleted": {}})]

    def __call__(self, r: httpx.Request) -> httpx.Response:
        if r.url.host == "login.microsoftonline.com":
            self.tokens += 1
            assert b"client_secret=app-secret" in r.content and r.url.path == "/tid/oauth2/v2.0/token"
            return httpx.Response(200, json={"access_token": "AT", "expires_in": 3600})
        if r.url.host == "cdn.sharepoint.com":
            assert "authorization" not in r.headers
            return httpx.Response(200, content=self.files[r.url.path[1:]][1])
        assert r.headers["authorization"] == "Bearer AT"
        path = r.url.path.removeprefix("/v1.0")
        if path.startswith("/sites/"):
            return httpx.Response(200, json={"value": [{"id": "d1", "name": "Documents"}, {"id": "d2", "name": "Private"}]})
        if path.endswith("/root/delta"):
            since = int(r.url.params.get("token", "0"))
            if since and self.expired:
                self.expired = False
                return httpx.Response(410)
            return httpx.Response(200, json={"value": [{"id": "root", "folder": {}}, *(x for c, x in self.log if c > since)], "@odata.deltaLink": f"https://graph.microsoft.com/v1.0{path}?token={self.clock}"})
        iid = path.split("/")[4]
        if path.endswith("/permissions"):
            return httpx.Response(200, json={"value": self.perms.get(iid, [])})
        return httpx.Response(302, headers={"location": f"https://cdn.sharepoint.com/{iid}"})


def _sp(**kw: Any) -> ContentSourceConfig:
    return _cfg(**{
        "kind": "sharepoint", "site_id": "acme.sharepoint.com,1,2", "libraries": ["documents"], "spaces": [], "base_url_env": None, "user_env": None, "token_env": None,
        "azure_tenant_env": "KG_FABRIC_CONN_AZ", "client_id_env": "KG_FABRIC_CONN_CID", "client_secret_env": "KG_FABRIC_CONN_SEC", **kw,
    })


@pytest.mark.asyncio
async def test_sharepoint_files_and_their_permissions() -> None:
    w = Share()
    w.put("a", "guide.docx", _docx("Wire cutoff is 17:00."))
    w.put("b", "notes.md", b"# Notes\n\nReturns take two days.")
    w.put("c", "scan.zip", b"zip")
    grp = {"roles": ["read"], "grantedToV2": {"group": {"id": "G1"}}}
    w.perms = {
        "a": [
            grp,
            {"roles": ["write"], "grantedToV2": {"user": {"id": "U1", "email": "Ann@acme.com"}}},
            {"roles": ["read"], "grantedToV2": {"user": {"id": "U2"}}, "expirationDateTime": "2020-01-01T00:00:00Z"},
            {"roles": ["read"], "link": {"scope": "organization"}},
            {"roles": ["read"], "link": {"scope": "users"}, "grantedToIdentitiesV2": [{"user": {"id": "U3"}}]},
        ],
        "b": [{"roles": ["read"], "grantedToV2": {"siteGroup": {"id": "5", "displayName": "Ops Visitors"}}}],
        "c": [grp],
    }
    s = await _svc(w, _sp())
    rep = await s.sources.sync(T, "wiki")
    acl = await _acl(s)
    assert acl["d1/a"] == ["group:g1", "user:ann@acme.com", "user:u1", "user:u3"]
    assert acl["d1/b"] == ["sitegroup:acme.sharepoint.com,1,2:5"] and "Ops Visitors" in rep["warnings"][0]
    assert rep["skipped"] == {"file type .zip": 1} and "Wire cutoff" in await _texts(s)
    await s.sources.register(_sp(principal_map={"sitegroup:5": ["group:G9"]}))
    await s.sources.sync(T, "wiki")
    assert (await _acl(s))["d1/b"] == ["group:g9"] and w.tokens == 2  # one token per sync

    w.put("b", "notes.md", b"# Notes\n\nReturns take three days.")
    w.drop("a")
    rep = await s.sources.sync(T, "wiki")
    assert (rep["updated"], rep["removed"]) == (1, 1) and "three days" in await _texts(s) and "Wire" not in await _texts(s)
    # The bookmark ran out, and a file went away without a notice
    w.expired = True
    w.log = [e for e in w.log if e[1]["id"] != "b"]
    rep = await s.sources.sync(T, "wiki")
    assert rep["removed"] == 1 and "three days" not in await _texts(s)


# ---- the service around it ------------------------------------------------------------


@pytest.mark.asyncio
async def test_rest_job_and_schedule() -> None:
    w = Cloud()
    w.page("1", "<p>" + "Wire Transfer settles through Fedwire. " * 12 + "</p>")
    s = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    s.sources.transport = httpx.MockTransport(w)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_kg_fabric_app(service=s)), base_url="http://t") as c:
        q = {"tenant_id": T}
        body = _cfg().model_dump()
        assert (await c.post("/v1/sources", json={**body, "token_env": "PGVECTOR_DSN"})).status_code == 400
        assert (await c.post("/v1/sources", json={**body, "spaces": []})).status_code == 400
        assert (await c.post("/v1/sources", json={**body, "token": "abc"})).status_code == 422
        assert (await c.post("/v1/sources", json=body)).status_code == 200
        chk = (await c.post("/v1/sources/wiki/check", params=q)).json()
        assert chk["would_read"] == 1 and chk["examples"][0]["readers"] == ["group:staff"]
        assert await _acl(s) == {} and (await c.get("/v1/sources", params=q)).json()["sources"][0]["last_sync"] is None
        r = await c.post("/v1/sources/wiki/sync", params=q)
        assert r.status_code == 202 and r.json()["kind"] == "source_sync"
        for _ in range(200):
            jobs = (await c.get("/v1/jobs", params=q)).json()
            if len(jobs) == 2 and all(j["status"] == "COMPLETED" for j in jobs):
                break
            await asyncio.sleep(0.02)
        assert {j["kind"] for j in jobs} == {"source_sync", "build"} and all(j["status"] == "COMPLETED" for j in jobs), jobs
        src = (await c.get("/v1/sources", params=q)).json()["sources"][0]
        assert src["last_sync"]["added"] == 1 and "s3cret" not in json.dumps(src)
        assert (await c.post("/v1/sources/nope/sync", params=q)).status_code == 404
        # The schedule: nothing is due yet, then it is
        out = await s.run_scheduled_sync_cycle([T])
        assert out["tenants_synced"][T]["sources_synced"] == {}
        [(cfg, state)] = await s.vector_store.list_content_sources(T)
        await s.vector_store.save_content_source(cfg, {**state, "tried_at": "2026-01-01T00:00:00+00:00"})
        out = await s.run_scheduled_sync_cycle([T])
        assert out["tenants_synced"][T]["sources_synced"]["wiki"]["status"] == SyncJobStatus.COMPLETED.value
        assert (await c.delete("/v1/sources/wiki", params=q)).json()["items_removed"] == 1
        assert await _acl(s) == {} and (await c.get("/v1/sources", params=q)).json() == {"sources": []}


@pytest.mark.asyncio
async def test_only_a_platform_admin_connects_a_source() -> None:
    s = await _svc(Cloud(), _cfg(principal_map={"group:staff": ["group:x"]}))
    token = set_current_principal(AuthPrincipal(subject="w", tenant_id=T, roles={"reader", "writer"}))
    try:
        for call in (s.sources.register(_cfg()), s.sources.delete(T, "wiki"), s.sources.check(T, "wiki"), s.sources.submit(T, "wiki", allow_large_delete=True)):
            with pytest.raises(Exception, match="(?i)admin|403"):
                await call
        [row] = await s.sources.list(T)
        assert "token_env" not in row and "principal_map" not in row
    finally:
        reset_current_principal(token)


def test_principal_tokens_come_only_from_named_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    claims = {"groups": ["G1"], "oid": "U1", "email": "Ann@Acme.com"}
    monkeypatch.delenv("KG_FABRIC_JWT_PRINCIPAL_CLAIMS", raising=False)
    assert principal_tokens(claims) == []
    monkeypatch.setenv("KG_FABRIC_JWT_PRINCIPAL_CLAIMS", "group=groups, user=oid,user=missing")
    assert principal_tokens(claims) == ["group:g1", "user:u1"]
    monkeypatch.setenv("KG_FABRIC_JWT_PRINCIPAL_CLAIMS", "admin=groups")
    with pytest.raises(ValueError):
        principal_tokens(claims)


# ---- text ------------------------------------------------------------------------------


def test_confluence_text_keeps_order_tables_code_and_links() -> None:
    md = storage_to_markdown(
        "<h2>Cutoff &amp; times</h2><p>See <ac:link><ri:page ri:content-title='Wire Guide' /></ac:link>.<br/>Now.</p>"
        "<table><tbody><tr><th>Rail</th><th>Cutoff</th></tr><tr><td><p>Fed|wire</p></td><td><ul><li>17:00</li></ul></td></tr></tbody></table>"
        "<p>After.</p><ol><li>One<ul><li>Nested</li></ul></li><li>Two</li></ol>"
        "<ac:structured-macro ac:name='code'><ac:parameter ac:name='language'>sql</ac:parameter><ac:plain-text-body><![CDATA[select 1\n  from t]]></ac:plain-text-body></ac:structured-macro>"
        "<ac:structured-macro ac:name='info'><ac:parameter ac:name='title'>Mind</ac:parameter><ac:rich-text-body><p>Note this.</p></ac:rich-text-body></ac:structured-macro>"
    )
    assert "## Cutoff & times" in md and "See Wire Guide. Now." in md and "language" not in md and "\nsql" not in md
    assert "| Rail | Cutoff |\n| --- | --- |\n| Fed\\|wire | - 17:00 |" in md
    assert "1. One" in md and "  - Nested" in md and "2. Two" in md and "```\nselect 1\n  from t\n```" in md
    assert md.index("| Rail") < md.index("After.") < md.index("Note this.") and "Mind" in md


def test_word_files_with_entities_are_refused() -> None:
    assert docx_to_markdown(_docx("a", "b")) == "a\n\nb"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", '<!DOCTYPE x [<!ENTITY a "aa">]><x/>')
    with pytest.raises(ValueError):
        docx_to_markdown(buf.getvalue())


# ---- folders and other adapters ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_folder_with_access_files(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("KG_FABRIC_CONN_DOCS", str(tmp_path))
    (tmp_path / "hr" / "pay").mkdir(parents=True)
    (tmp_path / "open").mkdir()
    (tmp_path / "bad").mkdir()
    (tmp_path / "open" / "guide.md").write_text("# Travel guide\n\nBook early.", encoding="utf-8")
    (tmp_path / "hr" / "rules.html").write_text("<h1>Rules</h1><p>Be kind.</p>", encoding="utf-8")
    (tmp_path / "hr" / "pay" / "bands.docx").write_bytes(_docx("Band one starts at 50k."))
    (tmp_path / "bad" / "x.txt").write_text("hidden text", encoding="utf-8")
    (tmp_path / "open" / "T-1.json").write_text(json.dumps({"key": "T-1", "summary": "Printer broken", "description": "It smokes.", "comments": [{"by": "ann", "text": "Pull the plug"}], "assignee": "bob", "updated_at": "2026-01-02"}), encoding="utf-8")
    (tmp_path / "open" / "movie.mp4").write_bytes(b"x")
    (tmp_path / "hr" / ".access.json").write_text('{"readers": ["group:HR", "group:legal"]}', encoding="utf-8")
    (tmp_path / "hr" / "pay" / ".access.json").write_text('{"readers": ["group:hr", "group:everyone"]}', encoding="utf-8")
    (tmp_path / "bad" / ".access.json").write_text("{oops", encoding="utf-8")
    cfg = _cfg(kind="folder", base_url_env="KG_FABRIC_CONN_DOCS", spaces=[], user_env=None, token_env=None, default_readers=["public"], options={"json_id": "key"})
    s = await _svc(None, cfg)
    rep = await s.sources.sync(T, "wiki")
    acl = await _acl(s)
    assert acl == {"open/guide.md": ["public"], "T-1": ["public"], "hr/rules.html": ["group:hr", "group:legal"], "hr/pay/bands.docx": ["group:hr"], "bad/x.txt": [NOBODY]}
    text = await _texts(s)
    assert "Printer broken" in text and "Pull the plug" in text and "assignee: bob" in text.lower() or "Assignee" in text
    assert rep["skipped"] == {"file type .mp4": 1} and "bad/.access.json" in rep["warnings"][0]
    assert (await s.sources.sync(T, "wiki"))["updated"] == 0
    (tmp_path / "open" / "guide.md").write_text("# Travel guide\n\nBook late.", encoding="utf-8")
    os.remove(tmp_path / "hr" / "rules.html")
    rep = await s.sources.sync(T, "wiki")
    assert (rep["updated"], rep["removed"]) == (1, 1) and "Book late" in await _texts(s)
    for bad in ({"spaces": [".."]}, {"spaces": ["nope"]}):
        await s.sources.register(cfg.model_copy(update=bad))
        with pytest.raises(SourceError):
            await s.sources.sync(T, "wiki")
    with pytest.raises(ValueError, match="default_readers"):
        await s.sources.register(cfg.model_copy(update={"default_readers": []}))


@pytest.mark.asyncio
async def test_an_adapter_from_outside() -> None:
    from enterprise_kg_fabric.connectors import Loaded, Scan, SourceItem, register_adapter
    from enterprise_kg_fabric.connectors.registry import _KINDS

    class Wiki:
        def __init__(self, cfg: ContentSourceConfig, transport: Any = None) -> None:
            self.warnings: set[str] = set()

        async def scan(self, known: Any, state: Any, full: bool) -> Scan:
            return Scan([SourceItem(item_id="1", version="1", title="One"), SourceItem(item_id="2", version="1", title="Two")], set())

        async def access(self, item: SourceItem) -> list[str]:
            return ["group:x"] if item.item_id == "1" else []

        async def load(self, item: SourceItem) -> Loaded:
            return Loaded(f"text {item.title}", {"page_id": item.item_id})

        async def close(self) -> None: ...

    register_adapter("my_wiki", Wiki)
    try:
        s = await _svc(None, _cfg(kind="my_wiki", base_url_env=None, user_env=None, token_env=None))
        await s.sources.sync(T, "wiki")
        assert await _acl(s) == {"1": ["group:x"], "2": [NOBODY]}  # an empty answer is not "public"
        with pytest.raises(ValueError, match="already"):
            register_adapter("folder", Wiki)
        with pytest.raises(ValueError, match="no adapter"):
            await s.sources.register(_cfg(kind="unknown"))
        with pytest.raises(ValueError, match="options"):
            await s.sources.register(_cfg(options={"api_token": "x"}))
    finally:
        _KINDS.pop("my_wiki")


def test_passages_have_whole_words_no_bare_headings_and_the_set_length(monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.models import RawDocumentInput

    words = " ".join(f"alphabet{i}" for i in range(400))
    text = f"# Guide\n\n## Rules\n\n### Limits\n\n{words[:600]}\n\n{words[600:1200]}\n\n## Empty\n\n## Last\n\nThe end."
    doc = RawDocumentInput(doc_id="d", kb_id="k", tenant_id="t", title="Guide", content=text)

    def split(chars: str) -> list:
        monkeypatch.setenv("KG_FABRIC_CHUNK_CHARS", chars)
        return EnterpriseKGOntologyService.from_env().ingestion.node_parser.parse_documents_batch([doc])

    small, large = split("650"), split("2000")
    assert len(small) > len(large)
    bodies = [c.text.split("] ", 1)[1] for c in small]
    assert "## Rules" not in bodies and "# Guide" not in bodies and "## Empty" in bodies, "an empty section stays findable"
    assert small[0].section_path == "Guide > Rules > Limits"
    second = bodies[1].split()[0]
    assert second.startswith("alphabet") and second in words.split()


async def test_a_bad_character_or_a_refused_document_does_not_stop_the_others(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.md").write_text("Alpha rules \x00 apply.", encoding="utf-8")
    (tmp_path / "b.md").write_text("Beta rules apply.", encoding="utf-8")
    (tmp_path / "c.md").write_text("Gamma rules apply.", encoding="utf-8")
    monkeypatch.setenv("KG_FABRIC_CONN_DOCS", str(tmp_path))
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.sources.register(ContentSourceConfig(source_id="f", tenant_id="t", kind="folder", kb_id="kb", base_url_env="KG_FABRIC_CONN_DOCS", default_readers=["public"]))
    real = svc.ingestion.ingest_raw_documents

    async def picky(docs, *a, **k):
        if any("Beta" in d.content for d in docs):
            raise ValueError("cannot store this")
        return await real(docs, *a, **k)

    monkeypatch.setattr(svc.ingestion, "ingest_raw_documents", picky)
    r = await svc.sources.sync("t", "f")
    assert (r["added"], r["failed_count"], r["status"]) == (2, 1, "partial")
    monkeypatch.setattr(svc.ingestion, "ingest_raw_documents", real)
    r = await svc.sources.sync("t", "f")
    assert r["failed_count"] == 0 and r["updated"] == 1, "the refused one is read again"
    texts = [c.text for c in svc.vector_store._kb_tables["kb"].values()]
    assert len(texts) == 3 and not any("\x00" in t for t in texts)
