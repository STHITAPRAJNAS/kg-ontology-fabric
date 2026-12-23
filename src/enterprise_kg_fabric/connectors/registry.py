from __future__ import annotations

from typing import Any

from .base import _ENV, ENV_FIELDS, ContentSourceConfig
from .confluence import ConfluenceCloud, ConfluenceDataCenter
from .sharepoint import SharePoint

Connector = ConfluenceCloud | ConfluenceDataCenter | SharePoint
_KINDS = {"confluence_cloud": ConfluenceCloud, "confluence_dc": ConfluenceDataCenter, "sharepoint": SharePoint}


def validate_source(cfg: ContentSourceConfig) -> None:
    """A source may only name variables set aside for connectors, so it cannot send other secrets away."""
    for f in ENV_FIELDS:
        name = getattr(cfg, f)
        if name and not _ENV.match(name):
            raise ValueError(f"'{f}' must name an environment variable that starts with KG_FABRIC_CONN_ (got '{name}').")
    need = ("azure_tenant_env", "client_id_env", "client_secret_env", "site_id") if cfg.kind == "sharepoint" else ("base_url_env", "token_env", "spaces")
    missing = [f for f in need if not getattr(cfg, f)]
    if missing:
        raise ValueError(f"A {cfg.kind} source also needs: {', '.join(missing)}.")


def build_connector(cfg: ContentSourceConfig, transport: Any = None) -> Connector:
    return _KINDS[cfg.kind](cfg, transport)
