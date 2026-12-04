"""Signing and verifying the principal forwarded to tools.

The token is a compact JWS (HS256) with claims ``sub``, ``roles``, ``claims``, ``run_id``, ``agent``, ``iss``,
``iat`` and ``exp``. Tool servers that are not written in Python verify it with any standard JWT library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Callable
from typing import Any

from atliq.agents.context import Principal
from atliq.errors import InvalidPrincipal

__all__ = ["PrincipalSigner", "verify_principal"]


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _sign(key: bytes, signing_input: bytes) -> bytes:
    return hmac.new(key, signing_input, hashlib.sha256).digest()


class PrincipalSigner:
    """``PrincipalSigner(key, ttl_s=300, issuer="atliq")`` configured on the agent or workflow."""

    def __init__(
        self, key: bytes, ttl_s: int = 300, issuer: str = "atliq", *, now: Callable[[], float] | None = None
    ) -> None:
        if not key:
            raise ValueError("PrincipalSigner needs a non-empty key")
        self._key = key
        self.ttl_s = ttl_s
        self.issuer = issuer
        self._now = now or time.time

    def __repr__(self) -> str:  # never shows the key
        return f"PrincipalSigner(issuer={self.issuer!r}, ttl_s={self.ttl_s})"

    def sign(self, principal: Principal, *, run_id: str, agent: str) -> str:
        iat = int(self._now())
        claims = {
            "sub": principal.id,
            "roles": list(principal.roles),
            "claims": principal.claims,
            "run_id": run_id,
            "agent": agent,
            "iss": self.issuer,
            "iat": iat,
            "exp": iat + int(self.ttl_s),
        }
        header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
        body = _b64(json.dumps(claims, separators=(",", ":"), default=str).encode())
        signing_input = f"{header}.{body}".encode("ascii")
        return f"{header}.{body}.{_b64(_sign(self._key, signing_input))}"


def verify_principal(
    token: str,
    key: bytes,
    max_age_s: int = 300,
    issuer: str = "atliq",
    *,
    now: Callable[[], float] | None = None,
) -> Principal:
    """Verify a forwarded principal token and return the principal.

    Raises :class:`InvalidPrincipal` on a malformed token, a bad signature, the wrong issuer, an expired
    token (``exp``) or one older than ``max_age_s`` (``iat``).
    """
    current = (now or time.time)()
    parts = token.split(".") if isinstance(token, str) else []
    if len(parts) != 3:
        raise InvalidPrincipal("malformed principal token")
    header_b64, body_b64, sig_b64 = parts
    try:
        header = json.loads(_unb64(header_b64))
        claims: dict[str, Any] = json.loads(_unb64(body_b64))
        signature = _unb64(sig_b64)
    except (ValueError, json.JSONDecodeError) as exc:
        raise InvalidPrincipal("malformed principal token") from exc
    if header.get("alg") != "HS256":
        raise InvalidPrincipal("unsupported signing algorithm")
    expected = _sign(key, f"{header_b64}.{body_b64}".encode("ascii"))
    if not hmac.compare_digest(expected, signature):
        raise InvalidPrincipal("bad signature")
    if claims.get("iss") != issuer:
        raise InvalidPrincipal(f"wrong issuer: {claims.get('iss')!r}")
    exp = claims.get("exp")
    iat = claims.get("iat")
    if not isinstance(exp, (int, float)) or not isinstance(iat, (int, float)):
        raise InvalidPrincipal("token has no iat/exp")
    if current >= exp:
        raise InvalidPrincipal("token expired")
    if current - iat > max_age_s:
        raise InvalidPrincipal("token older than max_age_s")
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise InvalidPrincipal("token has no subject")
    return Principal(sub, roles=claims.get("roles") or (), claims=claims.get("claims") or {})
