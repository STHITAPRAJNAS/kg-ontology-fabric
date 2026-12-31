"""Tells a database that is gone from an error in a query."""

from __future__ import annotations

import asyncio
import socket

_GONE = {"ServiceUnavailable", "SessionExpired", "EndpointConnectionError", "ConnectTimeoutError", "ReadTimeoutError", "ConnectionClosedError", "CannotConnectNowError", "AdminShutdownError", "ConnectionDoesNotExistError"}  # fmt: skip


def store_is_gone(exc: BaseException) -> bool:
    """A database that cannot be reached, in contrast to an error in a query."""
    return isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError, socket.gaierror)) or type(exc).__name__ in _GONE
