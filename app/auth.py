"""API key authentication (HTTP + WebSocket) with per-key rate limiting.

Accepted credentials:
  * `X-API-Key: <key>` header (primary)
  * `Authorization: Bearer <key>` (lets the OpenAI SDKs work unchanged)
  * `?api_key=<key>` query parameter, WebSocket only (browsers cannot set WS headers)
"""

from __future__ import annotations

import hashlib
import math
import secrets

from fastapi import HTTPException, Request, Security, WebSocket, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.rate_limit import RateLimiter

api_key_header = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="API key issued for this service."
)
bearer_scheme = HTTPBearer(
    auto_error=False, description="Alternative to X-API-Key, for OpenAI SDK compatibility."
)


def _is_valid_key(candidate: str, keys: list[str]) -> bool:
    # Compare against every key so timing does not reveal which one matched.
    valid = False
    for key in keys:
        valid |= secrets.compare_digest(candidate.encode(), key.encode())
    return valid


def key_fingerprint(key: str) -> str:
    """Stable, non-reversible identifier for logs and rate-limit buckets."""
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _resolve_identity(settings: Settings, key: str | None, client_host: str | None) -> str | None:
    """Return the caller identity, or None if the credentials are not acceptable."""
    if not settings.require_auth:
        return f"key:{key_fingerprint(key)}" if key else f"ip:{client_host or 'unknown'}"
    if key and _is_valid_key(key, settings.api_keys):
        return f"key:{key_fingerprint(key)}"
    return None


async def authorize(
    request: Request,
    x_api_key: str | None = Security(api_key_header),
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> str:
    """FastAPI dependency: authenticate the caller and enforce the rate limit."""
    settings: Settings = request.app.state.settings
    key = x_api_key or (bearer.credentials if bearer else None)
    identity = _resolve_identity(settings, key, request.client.host if request.client else None)

    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key." if key else "Missing API key. Send it in the X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    limiter: RateLimiter = request.app.state.rate_limiter
    result = limiter.check(identity)
    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Retry later.",
            headers={
                "Retry-After": str(max(1, math.ceil(result.retry_after))),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    request.state.identity = identity
    return identity


async def authorize_websocket(websocket: WebSocket) -> str | None:
    """Authenticate a WebSocket before accepting it.

    On failure the handshake is rejected (close code 1008) and None is returned.
    """
    settings: Settings = websocket.app.state.settings
    key = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
    if not key:
        auth = websocket.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()

    client_host = websocket.client.host if websocket.client else None
    identity = _resolve_identity(settings, key, client_host)
    if identity is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid or missing API key")
        return None

    if not websocket.app.state.rate_limiter.check(identity).allowed:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Rate limit exceeded")
        return None
    return identity
