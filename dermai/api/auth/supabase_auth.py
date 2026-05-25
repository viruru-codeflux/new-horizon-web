"""
DermAI — Supabase Phone-OTP Authentication Service

Handles:
  • Sending phone OTP via Supabase Auth
  • Verifying OTP and returning JWT session
  • Refreshing expired tokens
  • Decoding and validating Supabase JWTs
  • Creating / fetching user profiles

Usage:
    from api.auth.supabase_auth import AuthService
    auth = AuthService()
    await auth.send_otp("+919876543210")
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import jwt
from supabase import create_client, Client

from api.config import settings

logger = logging.getLogger("dermai.auth")


# ── Supabase client (admin — uses service role key for profile writes) ──
def _get_supabase_admin() -> Client:
    """Return a service-role Supabase client for admin operations."""
    return create_client(settings.supabase_url, settings.supabase_service_key)


def _get_supabase_anon() -> Client:
    """Return an anon-key Supabase client for auth flows."""
    return create_client(settings.supabase_url, settings.supabase_anon_key)


# ── Data types ───────────────────────────────────────────
@dataclass
class AuthSession:
    """Parsed auth session returned after OTP verification."""
    access_token: str
    refresh_token: str
    user_id: str
    phone: str
    expires_in: int
    role: Optional[str] = None  # populated from profiles table


@dataclass
class UserProfile:
    """User profile from the profiles table."""
    id: str
    role: str
    phone: Optional[str]
    full_name: Optional[str]
    avatar_url: Optional[str]


# ── Auth Service ─────────────────────────────────────────
class AuthService:
    """Supabase phone-OTP authentication operations."""

    def __init__(self) -> None:
        self._anon = _get_supabase_anon()
        self._admin = _get_supabase_admin()

    # ── 1. Send OTP ──────────────────────────────────────
    async def send_otp(self, phone: str) -> dict[str, Any]:
        """Request a phone OTP from Supabase Auth.

        Args:
            phone: E.164 phone number, e.g. "+919876543210"

        Returns:
            Dict confirming message_id from Supabase.
        """
        try:
            result = self._anon.auth.sign_in_with_otp({"phone": phone})
            logger.info(f"OTP sent to {phone[:6]}***")
            return {"success": True, "message": "OTP sent successfully"}
        except Exception as e:
            logger.error(f"OTP send failed for {phone[:6]}***: {e}")
            raise ValueError(f"Failed to send OTP: {str(e)}")

    # ── 2. Verify OTP ────────────────────────────────────
    async def verify_otp(self, phone: str, token: str) -> AuthSession:
        """Verify phone OTP and return a session.

        Args:
            phone: E.164 phone number.
            token: 6-digit OTP code.

        Returns:
            AuthSession with access_token, refresh_token, user_id.
        """
        try:
            result = self._anon.auth.verify_otp({
                "phone": phone,
                "token": token,
                "type": "sms",
            })

            session = result.session
            user = result.user

            if not session or not user:
                raise ValueError("Verification failed — no session returned")

            # Check if profile exists and get role
            profile = await self.get_profile(user.id)

            return AuthSession(
                access_token=session.access_token,
                refresh_token=session.refresh_token,
                user_id=user.id,
                phone=phone,
                expires_in=session.expires_in or 3600,
                role=profile.role if profile else None,
            )
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"OTP verify failed: {e}")
            raise ValueError(f"OTP verification failed: {str(e)}")

    # ── 3. Refresh token ─────────────────────────────────
    async def refresh_session(self, refresh_token: str) -> AuthSession:
        """Refresh an expired JWT using the refresh token.

        Args:
            refresh_token: The refresh_token from the original session.

        Returns:
            New AuthSession with fresh tokens.
        """
        try:
            result = self._anon.auth.refresh_session(refresh_token)
            session = result.session
            user = result.user

            profile = await self.get_profile(user.id)

            return AuthSession(
                access_token=session.access_token,
                refresh_token=session.refresh_token,
                user_id=user.id,
                phone=user.phone or "",
                expires_in=session.expires_in or 3600,
                role=profile.role if profile else None,
            )
        except Exception as e:
            logger.error(f"Token refresh failed: {e}")
            raise ValueError(f"Token refresh failed: {str(e)}")

    # ── 4. Decode JWT ────────────────────────────────────
    def decode_jwt(self, token: str) -> dict[str, Any]:
        """Decode and validate a Supabase JWT.

        Args:
            token: The access_token (JWT) string.

        Returns:
            Decoded JWT payload (sub, role, exp, etc.).

        Raises:
            ValueError: If token is expired or invalid.
        """
        try:
            payload = jwt.decode(
                token,
                settings.supabase_jwt_secret,
                algorithms=["HS256"],
                audience="authenticated",
            )
            return payload
        except jwt.ExpiredSignatureError:
            raise ValueError("Token has expired")
        except jwt.InvalidTokenError as e:
            raise ValueError(f"Invalid token: {str(e)}")

    # ── 5. Get profile ───────────────────────────────────
    async def get_profile(self, user_id: str) -> Optional[UserProfile]:
        """Fetch user profile from profiles table.

        Args:
            user_id: UUID of the user (= auth.users.id).

        Returns:
            UserProfile or None if profile doesn't exist.
        """
        try:
            result = (
                self._admin.table("profiles")
                .select("id, role, phone, full_name, avatar_url")
                .eq("id", user_id)
                .single()
                .execute()
            )
            if result.data:
                return UserProfile(**result.data)
            return None
        except Exception as e:
            logger.warning(f"Profile fetch failed for {user_id}: {e}")
            return None

    # ── 6. Create / update profile ───────────────────────
    async def upsert_profile(
        self,
        user_id: str,
        role: str = "user",
        full_name: str = "",
        phone: str = "",
    ) -> UserProfile:
        """Create or update a user profile.

        Args:
            user_id: UUID from auth.users.
            role: "user" or "doctor".
            full_name: Display name.
            phone: Phone number.

        Returns:
            The created/updated UserProfile.
        """
        data = {
            "id": user_id,
            "role": role,
            "full_name": full_name,
            "phone": phone,
        }

        result = (
            self._admin.table("profiles")
            .upsert(data)
            .execute()
        )

        logger.info(f"Profile upserted for {user_id} as {role}")
        return UserProfile(
            id=user_id,
            role=role,
            phone=phone,
            full_name=full_name,
            avatar_url=None,
        )

    # ── 7. Create doctor record ──────────────────────────
    async def create_doctor_profile(
        self,
        user_id: str,
        specialization: str = "Dermatology",
        clinic_name: str = "",
        city: str = "",
    ) -> None:
        """Create a doctor record after role selection.

        Args:
            user_id: UUID (must already have profiles.role = 'doctor').
            specialization: Medical specialization.
            clinic_name: Clinic name.
            city: City.
        """
        data = {
            "id": user_id,
            "specialization": specialization,
            "clinic_name": clinic_name,
            "city": city,
        }

        self._admin.table("doctors").upsert(data).execute()
        logger.info(f"Doctor profile created for {user_id}")
