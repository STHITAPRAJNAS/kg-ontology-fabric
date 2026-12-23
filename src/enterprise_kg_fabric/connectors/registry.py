"""
Which adapter reads which kind of source. Others can be added in code with `register_adapter`, or by an
installed package with an entry point in the group `enterprise_kg_fabric.sources`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any

from .base import _ENV, ENV_FIELDS, NOBODY, ContentSourceConfig, SourceAdapter
from .confluence import ConfluenceCloud, ConfluenceDataCenter
from .folder import Folder
from .sharepoint import SharePoint

logger = logging.getLogger(__name__)
Factory = Callable[..., SourceAdapter]
_KINDS: dict[str, tuple[Factory, tuple[str, ...]]] = {
    "folder": (Folder, ("base_url_env", "default_readers")),
    "confluence_cloud": (ConfluenceCloud, ("base_url_env", "token_env", "spaces")),
    "confluence_dc": (ConfluenceDataCenter, ("base_url_env", "token_env", "spaces")),
    "sharepoint": (SharePoint, ("azure_tenant_env", "client_id_env", "client_secret_env", "site_id")),
}
_loaded = False


def register_adapter(kind: str, factory: Factory, needs: tuple[str, ...] = ()) -> None:
    """`factory(config, transport)` returns a `SourceAdapter`. `needs` names settings that must be given."""
    if kind in _KINDS and _KINDS[kind][0] is not factory:
        raise ValueError(f"There is already an adapter for '{kind}'.")
    _KINDS[kind] = (factory, needs)


def adapter_kinds() -> list[str]:
    global _loaded
    if not _loaded:
        _loaded = True
        for ep in entry_points(group="enterprise_kg_fabric.sources"):
            try:
                factory = ep.load()
                register_adapter(ep.name, factory, tuple(getattr(factory, "needs", ())))
            except Exception as exc:  # one broken package must not stop the others
                logger.warning("The source adapter '%s' could not be loaded: %s", ep.name, exc)
    return sorted(_KINDS)


def validate_source(cfg: ContentSourceConfig) -> None:
    """A source may only name variables set aside for connectors, so it cannot send other secrets away."""
    if cfg.kind not in adapter_kinds():
        raise ValueError(f"There is no adapter for '{cfg.kind}'. Known: {', '.join(adapter_kinds())}.")
    for f in ENV_FIELDS:
        name = getattr(cfg, f)
        if name and not _ENV.match(name):
            raise ValueError(f"'{f}' must name an environment variable that starts with KG_FABRIC_CONN_ (got '{name}').")
    missing = [f for f in _KINDS[cfg.kind][1] if not getattr(cfg, f)]
    if missing:
        raise ValueError(f"A {cfg.kind} source also needs: {', '.join(missing)}.")
    if any(k in str(name).lower() for name in cfg.options for k in ("token", "secret", "password", "key_id", "apikey", "api_key")):
        raise ValueError("Secrets do not belong in 'options'. Name an environment variable instead.")


def build_connector(cfg: ContentSourceConfig, transport: Any = None) -> SourceAdapter:
    adapter_kinds()
    return _KINDS[cfg.kind][0](cfg, transport)


__all__ = ["NOBODY", "adapter_kinds", "build_connector", "register_adapter", "validate_source"]
