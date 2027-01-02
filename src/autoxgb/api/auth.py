"""Optional bearer-token authentication for the Studio API and the MCP HTTP transport.

Authentication is off unless tokens are configured, so local single-user use is
unchanged. Configure tokens with either:

- ``AUTOXGB_API_TOKENS_FILE``: path to a TOML file::

      [[tokens]]
      name = "alice"
      sha256 = "<64 hex characters>"   # autoxgb hash-token prints this
      scopes = ["read", "train"]

- ``AUTOXGB_API_TOKENS``: the same entries inline, ``name:sha256:scope,scope``
  separated by ``;``.

Only SHA-256 hashes of tokens are stored. A request sends the token itself as
``Authorization: Bearer <token>``; it is hashed and compared in constant time
against every configured hash. Tokens and hashes are never logged.

Scopes nest: ``admin`` includes ``train``, and ``train`` includes ``read``.

- ``read``: list and inspect datasets, experiments and models; predict.
- ``train``: upload datasets, start or cancel training, write reports.
- ``admin``: delete anything, change the active model, download model files.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

from autoxgb.api.security import ASGIApp, Message, Receive, Scope, Send

TOKENS_FILE_ENV = "AUTOXGB_API_TOKENS_FILE"
TOKENS_ENV = "AUTOXGB_API_TOKENS"

READ, TRAIN, ADMIN = "read", "train", "admin"
SCOPES: tuple[str, ...] = (READ, TRAIN, ADMIN)
_IMPLIED: dict[str, frozenset[str]] = {
    READ: frozenset({READ}),
    TRAIN: frozenset({READ, TRAIN}),
    ADMIN: frozenset({READ, TRAIN, ADMIN}),
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

PUBLIC_PATHS: frozenset[str] = frozenset({"/health"})
"""Paths that never need a token (liveness probes)."""

_ADMIN_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PATCH", re.compile(r"^/api/models/[^/]+/active/?$")),
    ("GET", re.compile(r"^/api/models/[^/]+/download/?$")),
    ("HEAD", re.compile(r"^/api/models/[^/]+/download/?$")),
)
_READ_POSTS: tuple[re.Pattern[str], ...] = (re.compile(r"^/api/models/[^/]+/predict/?$"),)


class TokenConfigError(ValueError):
    """The token file or environment variable is malformed."""


def hash_token(token: str) -> str:
    """The SHA-256 hex digest stored in the token configuration."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    """An authenticated caller: the token's name and its granted scopes."""

    name: str
    scopes: frozenset[str]

    def allows(self, scope: str) -> bool:
        return scope in self.scopes

    def __repr__(self) -> str:  # keep hashes out of any repr
        return f"Principal(name={self.name!r}, scopes={sorted(self.scopes)!r})"


@dataclass(frozen=True)
class _Entry:
    principal: Principal
    digest: bytes

    def __repr__(self) -> str:
        return f"_Entry({self.principal!r})"


def _entry(name: Any, digest: Any, scopes: Any, where: str) -> _Entry:
    if not isinstance(name, str) or not name.strip():
        raise TokenConfigError(f"{where}: 'name' must be a non-empty string")
    if not isinstance(digest, str) or not _HEX64.match(digest.strip().lower()):
        raise TokenConfigError(f"{where}: 'sha256' must be 64 hex characters")
    if isinstance(scopes, str) or not isinstance(scopes, (list, tuple)) or not scopes:
        raise TokenConfigError(f"{where}: 'scopes' must be a non-empty list")
    granted: set[str] = set()
    for s in scopes:
        if s not in _IMPLIED:
            raise TokenConfigError(f"{where}: unknown scope {s!r} (use {', '.join(SCOPES)})")
        granted |= _IMPLIED[s]
    return _Entry(Principal(name.strip(), frozenset(granted)), bytes.fromhex(digest.strip()))


class TokenStore:
    """Hashed tokens and their scopes."""

    def __init__(self, entries: Iterable[_Entry]) -> None:
        self._entries = tuple(entries)
        if not self._entries:
            raise TokenConfigError("No tokens configured")

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"TokenStore({len(self)} tokens)"

    def authenticate(self, token: str) -> Optional[Principal]:
        """The principal for ``token``, or ``None``. Every entry is compared in constant time."""
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        match: Optional[Principal] = None
        for entry in self._entries:
            if hmac.compare_digest(digest, entry.digest):
                match = entry.principal
        return match

    @classmethod
    def from_toml(cls, path: str | os.PathLike[str]) -> "TokenStore":
        try:
            data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise TokenConfigError(f"Cannot read token file {str(path)!r}: {exc}") from exc
        tokens = data.get("tokens")
        if not isinstance(tokens, list):
            raise TokenConfigError(f"{path}: expected one or more [[tokens]] tables")
        entries = []
        for i, t in enumerate(tokens):
            where = f"{path} tokens[{i}]"
            if not isinstance(t, dict):
                raise TokenConfigError(f"{where}: expected a table")
            entries.append(_entry(t.get("name"), t.get("sha256"), t.get("scopes"), where))
        return cls(entries)

    @classmethod
    def from_env_value(cls, value: str) -> "TokenStore":
        entries = []
        for i, item in enumerate(p for p in value.split(";") if p.strip()):
            parts = item.strip().split(":")
            if len(parts) != 3:
                raise TokenConfigError(f"{TOKENS_ENV} entry {i}: expected name:sha256:scopes")
            name, digest, scopes = parts
            scope_list = [s.strip() for s in scopes.split(",") if s.strip()]
            entries.append(_entry(name, digest, scope_list, f"{TOKENS_ENV} entry {i}"))
        return cls(entries)


def load_token_store(environ: Optional[Mapping[str, str]] = None) -> Optional[TokenStore]:
    """Tokens from ``AUTOXGB_API_TOKENS_FILE`` and ``AUTOXGB_API_TOKENS``; ``None`` if neither is set."""
    env = os.environ if environ is None else environ
    entries: list[_Entry] = []
    path = env.get(TOKENS_FILE_ENV, "").strip()
    if path:
        entries.extend(TokenStore.from_toml(path)._entries)
    inline = env.get(TOKENS_ENV, "").strip()
    if inline:
        entries.extend(TokenStore.from_env_value(inline)._entries)
    return TokenStore(entries) if entries else None


def studio_route_scope(method: str, path: str) -> Optional[str]:
    """The scope a Studio API request needs; ``None`` for public paths."""
    if path in PUBLIC_PATHS:
        return None
    method = method.upper()
    if method == "DELETE":
        return ADMIN
    for m, pattern in _ADMIN_ROUTES:
        if m == method and pattern.match(path):
            return ADMIN
    if method in ("GET", "HEAD", "OPTIONS"):
        return READ
    if method == "POST" and any(p.match(path) for p in _READ_POSTS):
        return READ
    return TRAIN


def bearer_token(scope: Scope) -> Optional[str]:
    """The token from ``Authorization: Bearer <token>``, or ``None``."""
    for key, value in scope.get("headers", []):
        if key.lower() == b"authorization":
            scheme, _, token = value.decode("latin-1").strip().partition(" ")
            if scheme.lower() == "bearer" and token.strip():
                return token.strip()
            return None
    return None


async def _deny(scope: Scope, send: Send, status: int, required: Optional[str] = None) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
        return
    if status == 401:
        detail = "Missing or invalid bearer token"
        challenge = 'Bearer realm="autoxgb"'
    else:
        detail = f"Token lacks the {required!r} scope"
        challenge = f'Bearer realm="autoxgb", error="insufficient_scope", scope="{required}"'
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", challenge.encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BearerTokenGuard:
    """ASGI middleware: require a bearer token with the scope ``required_scope`` names.

    ``required_scope(method, path)`` returns the scope a request needs, or ``None`` for
    a public path. CORS preflight requests (``OPTIONS`` with
    ``Access-Control-Request-Method``) pass through so the browser can learn that the
    ``Authorization`` header is allowed.
    """

    def __init__(
        self,
        app: ASGIApp,
        store: TokenStore,
        required_scope: Callable[[str, str], Optional[str]] = studio_route_scope,
    ) -> None:
        self.app = app
        self.store = store
        self.required_scope = required_scope

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        if method == "OPTIONS" and _has_header(scope, b"access-control-request-method"):
            await self.app(scope, receive, send)
            return
        required = self.required_scope(method, scope.get("path", ""))
        if required is None:
            await self.app(scope, receive, send)
            return
        principal = self._principal(scope)
        if principal is None:
            await _deny(scope, send, 401)
            return
        if not principal.allows(required):
            await _deny(scope, send, 403, required)
            return
        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, receive, send)

    def _principal(self, scope: Scope) -> Optional[Principal]:
        token = bearer_token(scope)
        return None if token is None else self.store.authenticate(token)


def _has_header(scope: Scope, name: bytes) -> bool:
    return any(k.lower() == name for k, _ in scope.get("headers", []))


ToolScope = Callable[[str], Awaitable[str]]


class MCPTokenGuard(BearerTokenGuard):
    """Bearer-token guard for the MCP HTTP transports.

    Every request needs at least ``read``. For a JSON-RPC ``tools/call`` the guard
    reads the body and asks ``tool_scope(tool_name)`` which scope the tool needs
    (``read`` for read-only tools, ``train`` otherwise), then passes the buffered
    body on to the MCP app.
    """

    def __init__(
        self, app: ASGIApp, store: TokenStore, tool_scope: ToolScope, max_body: int = 4 << 20
    ) -> None:
        super().__init__(app, store, lambda method, path: READ)
        self.tool_scope = tool_scope
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await super().__call__(scope, receive, send)
            return
        principal = self._principal(scope)
        if principal is None:
            await _deny(scope, send, 401)
            return
        if not principal.allows(READ):
            await _deny(scope, send, 403, READ)
            return
        chunks: list[bytes] = []
        size = 0
        more = True
        disconnected: Optional[Message] = None
        while more:
            message = await receive()
            if message["type"] != "http.request":
                disconnected = message
                break
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_body:
                await _too_large(send)
                return
            chunks.append(chunk)
            more = message.get("more_body", False)
        body = b"".join(chunks)
        for name in _called_tools(body):
            required = await self.tool_scope(name)
            if not principal.allows(required):
                await _deny(scope, send, 403, required)
                return

        resent = False

        async def resend() -> Message:
            nonlocal resent
            if not resent:
                resent = True
                if disconnected is not None:
                    return disconnected
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, resend, send)


def _called_tools(body: bytes) -> list[str]:
    try:
        payload = json.loads(body) if body else None
    except (ValueError, UnicodeDecodeError):
        return []  # the MCP app answers malformed JSON itself
    messages = payload if isinstance(payload, list) else [payload]
    names = []
    for m in messages:
        if isinstance(m, dict) and m.get("method") == "tools/call":
            params = m.get("params")
            name = params.get("name") if isinstance(params, dict) else None
            names.append(name if isinstance(name, str) else "")
    return names


async def _too_large(send: Send) -> None:
    body = b'{"detail":"Request body too large"}'
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def mcp_tool_scope(server: Any, *, read_tools: Iterable[str] = ()) -> ToolScope:
    """A ``tool_scope`` for :class:`MCPTokenGuard` built from the server's tool annotations.

    Read-only tools and any tools explicitly listed in ``read_tools`` (for
    example scoring tools whose ``readOnlyHint`` is false only because of
    governed audit ledger entries) need ``read``; every other or unknown tool
    needs ``train``.
    """
    explicit_read = frozenset(read_tools)
    cache: dict[str, str] = {}

    async def tool_scope(name: str) -> str:
        if not cache:
            for tool in await server.list_tools():
                ann = getattr(tool, "annotations", None)
                # mcp 2.x exposes snake_case fields; 1.x used the camelCase names.
                hint = getattr(ann, "read_only_hint", None)
                if hint is None:
                    hint = getattr(ann, "readOnlyHint", False)
                is_read = tool.name in explicit_read or bool(hint)
                cache[tool.name] = READ if is_read else TRAIN
        return cache.get(name, TRAIN)

    return tool_scope


NO_AUTH_WARNING = (
    "{service} is listening on {host} without authentication: anyone who can reach the "
    "port can read and change its data. Set AUTOXGB_API_TOKENS_FILE (see SECURITY.md) "
    "or pass --insecure-no-auth to acknowledge."
)
