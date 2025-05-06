# src/auth.py
"""
Swappable authentication middleware for the MCP server.

Design
------
    AuthMiddleware is an abstract base class with one method:
        verify(request_headers: dict) -> bool

    Two concrete implementations are provided:
        NoAuthMiddleware     — always returns True (Phase 1 default)
        BearerTokenMiddleware — validates Authorization: Bearer <token>

    get_auth_middleware() reads MCP_AUTH_MODE from the environment and
    returns the appropriate instance.  This is the ONLY place auth logic
    lives.  mcp_server.py calls it once at startup and never reads env
    vars directly.

Switching from no-auth to bearer auth requires only:
    1. Set MCP_AUTH_MODE=bearer in docker-compose / .env
    2. Set MCP_API_KEY=<your-secret>
    3. Restart the mcp-server container
    No code changes needed.

Usage
-----
    from src.auth import get_auth_middleware
    _auth = get_auth_middleware()          # called once at startup
    if not _auth.verify(request_headers):
        return error_response(401)
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class AuthMiddleware(ABC):
    """
    Abstract base class for MCP server authentication.

    Sub-classes implement verify() to decide whether a request should
    be allowed through based on its headers.
    """

    @abstractmethod
    def verify(self, request_headers: dict) -> bool:
        """
        Return True if the request is authorised, False otherwise.

        Parameters
        ----------
        request_headers : dict
            HTTP headers from the incoming MCP request.
            Keys are header names (case-insensitive lookup expected).

        Returns
        -------
        bool
            True  → allow the request.
            False → reject the request (caller returns 401/error).
        """


# ---------------------------------------------------------------------------
# Concrete implementations
# ---------------------------------------------------------------------------

class NoAuthMiddleware(AuthMiddleware):
    """
    Always authorises every request.  Used in Phase 1.

    Zero configuration required.  Swap to BearerTokenMiddleware after
    testing by changing MCP_AUTH_MODE without touching any code.
    """

    def verify(self, request_headers: dict) -> bool:  # noqa: ARG002
        return True


class BearerTokenMiddleware(AuthMiddleware):
    """
    Validates the Authorization: Bearer <token> header.

    Parameters
    ----------
    expected_token : str
        The secret token that clients must supply.
        Should be a strong random value (e.g. openssl rand -hex 32).
    """

    def __init__(self, expected_token: str) -> None:
        if not expected_token:
            raise ValueError("BearerTokenMiddleware requires a non-empty expected_token.")
        self._expected = f"Bearer {expected_token}"

    def verify(self, request_headers: dict) -> bool:
        """
        Return True only when the Authorization header matches exactly.

        Header lookup is case-insensitive to match HTTP semantics.
        """
        # Normalise keys to lowercase for case-insensitive matching.
        headers_lower = {k.lower(): v for k, v in request_headers.items()}
        auth_value = headers_lower.get("authorization", "")
        return auth_value == self._expected


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_auth_middleware() -> AuthMiddleware:
    """
    Read MCP_AUTH_MODE from the environment and return the matching middleware.

    Environment variables
    ---------------------
    MCP_AUTH_MODE : str
        ``"none"``   — no authentication (default, Phase 1)
        ``"bearer"`` — require Authorization: Bearer token

    MCP_API_KEY : str
        Required when MCP_AUTH_MODE=``"bearer"``.
        Raises ValueError if absent or empty.

    Returns
    -------
    AuthMiddleware
        The active auth middleware instance.

    Raises
    ------
    ValueError
        If MCP_AUTH_MODE is ``"bearer"`` but MCP_API_KEY is not set.
        If MCP_AUTH_MODE is an unrecognised value.
    """
    mode = os.getenv("MCP_AUTH_MODE", "none").strip().lower()

    if mode == "none":
        logger.info("MCP auth mode: none (all requests allowed).")
        return NoAuthMiddleware()

    if mode == "bearer":
        api_key = os.getenv("MCP_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "MCP_AUTH_MODE is 'bearer' but MCP_API_KEY is not set or is empty. "
                "Set MCP_API_KEY to a strong secret value."
            )
        logger.info("MCP auth mode: bearer token.")
        return BearerTokenMiddleware(api_key)

    raise ValueError(
        f"Unknown MCP_AUTH_MODE '{mode}'. Supported values: 'none', 'bearer'."
    )
