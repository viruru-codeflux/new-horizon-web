"""
DermAI — FastAPI JWT Middleware & Role Guards

Reads JWT from the `dermai_token` httpOnly cookie (NOT Bearer header).
Uses the custom OTP AuthService to decode JWTs.

Usage in routers:
    from api.middleware.auth import RequireUser, RequireDoctor

    @router.post("/analyze")
    async def analyze(user = RequireUser):
        ...

    @router.get("/doctor/patients")
    async def patients(doctor = RequireDoctor):
        ...
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request, status

from api.auth.otp_service import AuthService

logger = logging.getLogger("dermai.middleware")

# ── Singleton auth service ───────────────────────────────
_auth_service: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    """Lazy-init singleton AuthService."""
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthService()
    return _auth_service


# ── Core dependency: get_current_user ────────────────────
async def get_current_user(
    request: Request,
    auth: AuthService = Depends(get_auth_service),
) -> dict[str, Any]:
    """Validate JWT from cookie and return the authenticated user's profile.

    Raises:
        HTTPException 401: Missing or invalid token.
        HTTPException 403: Token valid but no profile found.
    """
    token = request.cookies.get("dermai_token")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    # Decode & validate JWT (raises 401 on failure)
    payload = auth.decode_jwt(token)

    # Temp JWT (new user) — not fully authenticated
    if payload.get("is_new_user"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Registration not complete",
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload — missing user ID",
        )

    # Fetch profile from Supabase
    profile = await auth.get_profile(user_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Profile not found — complete registration first",
        )

    return profile


# ── Role-based guard factory ─────────────────────────────
def require_role(required_role: str):
    """Create a dependency that enforces a specific role.

    Args:
        required_role: "user" or "doctor"

    Returns:
        FastAPI dependency that returns user profile dict or raises 403.
    """
    async def _guard(
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        user_role = user.get("role", "")
        if user_role != required_role and user_role != "admin" and required_role != "patient":
            if required_role == "user" and user_role == "patient":
                pass # allow patient to access user routes
            else:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Access denied — requires '{required_role}' role, you are '{user_role}'",
                )
        return user

    return _guard


# ── Convenience shortcuts ────────────────────────────────
# These are raw callables — use as Depends(RequireUser) in routers.

RequireUser = require_role("user")
"""FastAPI dependency function: ensures authenticated user with role='user'."""

RequireDoctor = require_role("doctor")
"""FastAPI dependency function: ensures authenticated user with role='doctor'."""

RequireAuth = get_current_user
"""FastAPI dependency function: ensures any authenticated user (any role)."""

