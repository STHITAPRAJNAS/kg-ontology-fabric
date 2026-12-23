"""
What every connector shares: the stored settings, the HTTP client, and the rule for who may read a page.

A page is visible to a caller who holds one of its tokens (`user:<id>`, `group:<id>`). The sources work
differently: a reader needs access to the space AND to every restricted page above. `readers_of_all`
turns the second form into the first without ever adding a reader.
"""
from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

# On a page that nobody may read, or whose permissions could not be read. An empty list would mean public.
NOBODY = "access:none"
MAX_PEOPLE = 2000
Principal = tuple[str, str]  # ("user" | "group" | "class" | "sitegroup", id)


class SourceError(RuntimeError):
    """The source cannot be read now. The sync stops, and what is indexed stays as it is."""


class SourceDenied(Exception):
    """The source refuses this one thing (403), or does not have it (404)."""


class ContentSourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^[A-Za-z0-9_.\-]{1,64}$")
    tenant_id: str = "enterprise_default"
    kind: str = Field(description="folder, confluence_cloud, confluence_dc, sharepoint, or an adapter that is installed.")
    kb_id: str = Field(min_length=1)
    domain_tag: str = "general"
    enabled: bool = True
    # Names of environment variables, never the values
    base_url_env: str | None = Field(default=None, description="Site address, or the path of a folder. Not needed for SharePoint in the public cloud.")
    user_env: str | None = Field(default=None, description="Confluence Cloud: the account's email. Leave out to send the token as Bearer.")
    token_env: str | None = None
    azure_tenant_env: str | None = None
    client_id_env: str | None = None
    client_secret_env: str | None = None
    # What to read
    spaces: list[str] = Field(default_factory=list, description="Confluence space keys, or folders below the root.")
    site_id: str | None = Field(default=None, description="SharePoint site id, as Microsoft Graph gives it.")
    libraries: list[str] = Field(default_factory=list, description="SharePoint library names. Empty means all.")
    max_file_mb: int = Field(default=25, ge=1, le=200)
    # Who may read it
    group_tokens: Literal["id", "name"] = Field(default="id", description="Confluence Cloud: name groups by id or by name in `group:` tokens.")
    principal_map: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Turns a principal of the source into your callers' tokens, such as {'sitegroup:5': ['group:<entra id>']}.",
    )
    everyone: list[str] = Field(
        default_factory=list, description="Source principals that contain every user of the source, such as 'class:all-licensed-users'.",
    )
    default_readers: list[str] = Field(default_factory=list, description="Folder: who may read files that no .access.json covers.")
    options: dict[str, Any] = Field(default_factory=dict, description="Settings of the adapter itself. Never put secrets here.")
    # When
    sync_every_minutes: int = Field(default=60, ge=5)
    permission_refresh_minutes: int = Field(
        default=0, ge=0, description="How old a checked permission may be. 0 checks every page at every sync.",
    )
    full_scan_hours: int = Field(default=24, ge=1, description="SharePoint: how often to compare everything, not only changes.")
    max_delete_fraction: float = Field(default=0.3, gt=0, le=1)


class SourceItem(BaseModel):
    """One page or file, and what this service knows about it."""

    tenant_id: str = ""
    source_id: str = ""
    item_id: str
    container: str = ""
    parent_id: str | None = None
    parent_type: str | None = None
    version: str = ""
    title: str = ""
    url: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)
    acl_groups: list[str] = Field(default_factory=lambda: [NOBODY])
    acl_checked_at: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    skipped: str | None = None
    error: str | None = None


@dataclass
class Scan:
    items: list[SourceItem]
    deleted: set[str]
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class Loaded:
    text: str
    metadata: dict[str, Any]
    skipped: str | None = None


class SourceAdapter(Protocol):
    """
    What a source has to offer. The sync does the rest: comparing, removing, permissions, retries.

    Raise `SourceError` when the source cannot be read now, and `SourceDenied` when it refuses one item.
    Everything else is counted as a failure of that one item, which is read again next time.
    """

    warnings: set[str]

    async def scan(self, known: dict[str, SourceItem], state: dict[str, Any], full: bool) -> Scan:
        """Every item, or only the changes since `state`. `version` must change when the text does."""
        ...

    async def access(self, item: SourceItem) -> list[str]:
        """Tokens of those who may read it. `[NOBODY]` when unknown, never an empty list."""
        ...

    async def load(self, item: SourceItem) -> Loaded: ...

    async def close(self) -> None: ...


class Http:
    """GETs JSON from one host, waits when told to, and tells "refused" from "not reachable"."""

    def __init__(self, base_url: str, transport: Any = None, tries: int = 5, sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> None:
        self.base = https_url(base_url)
        self.host = urlparse(self.base).netloc
        self.client = httpx.AsyncClient(transport=transport, timeout=60.0, follow_redirects=False)
        self.tries, self.sleep = tries, sleep
        self.gate = asyncio.Semaphore(6)
        self.auth: Callable[[], Awaitable[dict[str, str]]] | None = None

    async def close(self) -> None:
        await self.client.aclose()

    async def request(self, method: str, url: str, *, signed: bool = True, max_bytes: int | None = None, **kw: Any) -> httpx.Response:
        if url.startswith("/"):
            url = self.base + url
        parts = urlparse(url)
        if parts.scheme != "https" or (signed and parts.netloc != self.host):
            raise SourceError(f"Refused to send credentials to '{parts.scheme}://{parts.netloc}'.")
        why = ""
        headers = {"Accept": "application/json", **kw.pop("headers", {})}
        for n in range(self.tries):
            if signed and self.auth is not None:
                headers |= await self.auth()
            wait = min(2.0**n, 30.0)
            try:
                async with self.gate, self.client.stream(method, url, headers=headers, **kw) as r:
                    if r.status_code not in {429, 500, 502, 503, 504}:
                        body = bytearray()
                        async for part in r.aiter_bytes():
                            body += part
                            if max_bytes is not None and len(body) > max_bytes:
                                raise SourceDenied("too large")
                        # The body is already decompressed
                        hdrs = [(k, v) for k, v in r.headers.items() if k.lower() not in {"content-encoding", "content-length"}]
                        return httpx.Response(r.status_code, headers=hdrs, content=bytes(body), request=r.request)
                    why = f"HTTP {r.status_code}"
                    wait = _retry_after(r.headers.get("retry-after")) or wait
            except httpx.HTTPError as exc:
                why = type(exc).__name__
            if n + 1 < self.tries:
                await self.sleep(wait)
        raise SourceError(f"{parts.netloc} did not answer after {self.tries} tries ({why}).")

    async def get(self, url: str, params: dict[str, Any] | None = None, **kw: Any) -> Any:
        r = await self.request("GET", url, params=params, **kw)
        if r.status_code == 401:
            raise SourceError(f"{self.host} does not accept the credentials (HTTP 401).")
        if r.status_code in {403, 404}:
            raise SourceDenied(f"HTTP {r.status_code}")
        if r.status_code >= 300:
            raise SourceError(f"{self.host} answered HTTP {r.status_code}.")
        try:
            return r.json()
        except ValueError as exc:
            raise SourceError(f"{self.host} did not answer with JSON. Check the address.") from exc


def https_url(url: str) -> str:
    url = url.strip().rstrip("/")
    p = urlparse(url)
    if p.scheme != "https" or not p.netloc or "@" in p.netloc or p.query or p.fragment:
        raise ValueError("A source address must be a plain https:// address.")
    return url


def _retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        sec = float(raw)
    except ValueError:
        try:
            sec = (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return None
    return max(0.5, min(sec, 300.0))


_ENV = re.compile(r"^KG_FABRIC_CONN_[A-Z0-9_]{1,100}$")
ENV_FIELDS = ("base_url_env", "user_env", "token_env", "azure_tenant_env", "client_id_env", "client_secret_env")


def env(name: str | None) -> str:
    if not name or not _ENV.match(name):
        raise ValueError("A source needs the names of its KG_FABRIC_CONN_ environment variables.")
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"The environment variable '{name}' is not set.")
    return value


async def readers_of_all(
    sets: Sequence[Iterable[Principal]],
    *,
    everyone: set[Principal],
    members: Callable[[Principal], Awaitable[set[Principal]]],
    groups_of: Callable[[Principal], Awaitable[set[Principal]]],
    warn: Callable[[str], None],
) -> set[Principal]:
    """
    Those who are in every set. A group in both sets stays a group. Where one side names a group and the
    other a person or another group, the narrower (later) side is read down to people, and each is looked
    up on the wider side. A lookup that fails removes readers and never adds any.
    """
    result: set[Principal] | None = None
    for raw in sets:
        cur = set(raw)
        if result is None or result & everyone:
            result = cur
            continue
        if cur & everyone:
            continue
        both = result & cur
        people = {p for p in cur - both if p[0] == "user"}
        for group in sorted(p for p in cur - both if p[0] == "group"):
            try:
                people |= await members(group)
            except SourceDenied:
                warn(f"The members of group '{group[1]}' could not be read, so they get no access through it.")
            if len(people) > MAX_PEOPLE:
                warn(f"More than {MAX_PEOPLE} people share a restriction; only groups named on both sides keep access.")
                people = set()
                break
        wider = {p for p in result if p[0] == "group"}
        for person in sorted(people):
            if person in result:
                both.add(person)
            elif wider:
                try:
                    if await groups_of(person) & wider:
                        both.add(person)
                except SourceDenied:
                    warn("The groups of some people could not be read, so they get no access to restricted pages.")
        result = both
    return result or set()


def to_tokens(principals: Iterable[Principal], mapping: dict[str, list[str]], names: dict[Principal, list[str]] | None = None) -> list[str]:
    """`names` holds other ids of the same principal, such as a person's email."""
    known = {k.strip().lower(): v for k, v in mapping.items()}
    out: set[str] = set()
    for p in principals:
        own = f"{p[0]}:{p[1]}".lower()
        if own in known:
            out |= {t.strip().lower() for t in known[own] if t.strip()}
        else:
            out |= {own, *(f"{p[0]}:{n}".lower() for n in (names or {}).get(p, []) if n)}
    return sorted(out) or [NOBODY]
