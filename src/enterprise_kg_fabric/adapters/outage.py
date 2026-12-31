"""Tells apart a database that is gone, a table that cannot work, and any other error in a query."""

from __future__ import annotations

import asyncio
import socket

_GONE = {"ServiceUnavailable", "SessionExpired", "EndpointConnectionError", "ConnectTimeoutError", "ReadTimeoutError", "ConnectionClosedError", "CannotConnectNowError", "AdminShutdownError", "ConnectionDoesNotExistError", "TooManyConnectionsError"}  # fmt: skip


def store_is_gone(exc: BaseException) -> bool:
    """A database that cannot be reached or takes no more connections, in contrast to an error in a query."""
    return isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError, socket.gaierror)) or type(exc).__name__ in _GONE


def table_is_unusable(exc: BaseException) -> bool:
    """The next question would fail too: a missing table, column or right (SQLSTATE 42), or vectors of another size (22)."""
    return isinstance(exc, PermissionError) or str(getattr(exc, "sqlstate", None) or "")[:2] in {"42", "22"}
