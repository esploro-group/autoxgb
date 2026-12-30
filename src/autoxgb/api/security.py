"""Origin and Host checks for the Studio API.

By default the Studio API has no authentication: it is meant to run on a workstation
and be called by the Studio UI (optional bearer tokens live in ``auth.py``). A browser will still send requests to it from any web page
the user has open, so the API refuses requests that a browser marks as coming from
another site:

- A request with an ``Origin`` header must come from an allow-listed origin (by
  default the Vite dev server on port 3000) or from the API's own origin (for
  example the ``/docs`` page). Anything else gets ``403``, including "simple"
  cross-site form posts that CORS alone would not block, and WebSocket handshakes.
- When the server is bound to loopback, the ``Host`` header must name a loopback
  host. This blocks DNS-rebinding pages, which reach ``127.0.0.1`` through a
  hostname they control.

Requests without an ``Origin`` header (curl, scripts, the MCP server) are not
affected.
"""

from __future__ import annotations

import json
import os
from typing import Any, Awaitable, Callable, Iterable, List, Optional
from urllib.parse import urlsplit

DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
"""Origins allowed by default: the Studio's Vite dev server."""

LOOPBACK_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "::1")
"""Host names accepted in the ``Host`` header when the API is bound to loopback."""

CORS_ORIGINS_ENV = "AUTOXGB_CORS_ORIGINS"
ALLOWED_HOSTS_ENV = "AUTOXGB_ALLOWED_HOSTS"

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def normalise_origin(origin: str) -> str:
    """Return ``scheme://host[:port]`` in lower case, without a trailing slash."""
    origin = origin.strip().rstrip("/")
    parts = urlsplit(origin)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.path:
        raise ValueError(
            f"Invalid CORS origin {origin!r}: expected scheme://host[:port], "
            "for example http://localhost:3000"
        )
    return f"{parts.scheme}://{parts.netloc}".lower()


def validate_origins(origins: Iterable[str]) -> List[str]:
    """Normalise an origin allow-list. A wildcard is refused: list origins explicitly."""
    result: List[str] = []
    for origin in origins:
        if not origin.strip():
            continue
        if origin.strip() == "*":
            raise ValueError(
                "A wildcard CORS origin would let any website use the Studio API. "
                "List the origins that host the Studio UI instead."
            )
        normalised = normalise_origin(origin)
        if normalised not in result:
            result.append(normalised)
    return result


def split_env_list(value: Optional[str]) -> Optional[List[str]]:
    """Split a comma-separated environment variable; ``None`` if unset or blank."""
    if value is None or not value.strip():
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def is_loopback_host(host: str) -> bool:
    return host.strip("[]").lower() in LOOPBACK_HOSTS


def cors_origins_from_env() -> Optional[List[str]]:
    return split_env_list(os.environ.get(CORS_ORIGINS_ENV))


def allowed_hosts_from_env() -> Optional[List[str]]:
    """Hosts from ``AUTOXGB_ALLOWED_HOSTS``. Unset means loopback only; ``*`` disables the check."""
    hosts = split_env_list(os.environ.get(ALLOWED_HOSTS_ENV))
    if hosts is None:
        return list(LOOPBACK_HOSTS)
    if "*" in hosts:
        return None
    return hosts


def _host_name(host_header: str) -> str:
    """The host part of a ``Host`` header, without the port; IPv6 brackets removed."""
    host_header = host_header.strip().lower()
    if host_header.startswith("["):
        return host_header[1 : host_header.find("]")] if "]" in host_header else ""
    return host_header.rsplit(":", 1)[0] if ":" in host_header else host_header


class LocalOriginGuard:
    """ASGI middleware that refuses cross-site browser requests and foreign Host headers."""

    def __init__(
        self,
        app: ASGIApp,
        allowed_origins: Iterable[str],
        allowed_hosts: Optional[Iterable[str]] = None,
    ) -> None:
        self.app = app
        self.allowed_origins = set(validate_origins(allowed_origins))
        self.allowed_hosts = (
            None if allowed_hosts is None else {h.strip("[]").lower() for h in allowed_hosts}
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host_header = headers.get("host", "")

        if self.allowed_hosts is not None and _host_name(host_header) not in self.allowed_hosts:
            await self._refuse(scope, send, f"Host {host_header!r} is not allowed")
            return

        origin = headers.get("origin")
        if origin is not None and not self._origin_allowed(origin, scope, host_header):
            await self._refuse(scope, send, f"Origin {origin!r} is not allowed")
            return

        await self.app(scope, receive, send)

    def _origin_allowed(self, origin: str, scope: Scope, host_header: str) -> bool:
        try:
            origin = normalise_origin(origin)
        except ValueError:
            return False  # includes the opaque origin "null"
        if origin in self.allowed_origins:
            return True
        # Same origin: a page served by this API (e.g. /docs) calling the API.
        scheme = {"ws": "http", "wss": "https"}.get(scope.get("scheme", "http"), scope["scheme"])
        return bool(host_header) and origin == f"{scheme}://{host_header}".lower()

    @staticmethod
    async def _refuse(scope: Scope, send: Send, detail: str) -> None:
        if scope["type"] == "websocket":
            # Closing before accept makes the server reject the handshake with 403.
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
