"""
DermAI — Custom OTP Authentication Service

Generates, stores, and verifies OTPs using the `otp_codes` table in Supabase.
Issues custom JWTs signed with DERMAI_JWT_SECRET.
Uses raw httpx REST calls (no supabase-py SDK needed).
"""
from __future__ import annotations

import logging
import random
import string
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import quote

import jwt
import httpx
from fastapi import HTTPException, status

from api.config import settings

logger = logging.getLogger("dermai.auth.otp_service")

# ── In-memory rate limit tracker (per-phone) ─────────────
# Maps phone → list of timestamps of recent OTP requests
_otp_rate_limit: dict[str, list[float]] = {}
RATE_LIMIT_WINDOW = 300    # 5 minutes
RATE_LIMIT_MAX_REQUESTS = 5  # max 5 OTPs per 5 minutes


class AuthService:
    """Custom phone-OTP authentication operations."""

    def __init__(self) -> None:
        self.base_url = f"{settings.supabase_url}/rest/v1"
        self.headers = {
            "apikey": settings.supabase_service_key,
            "Authorization": f"Bearer {settings.supabase_service_key}",
            "Content-Type": "application/json",
        }

    # ── OTP Generation ───────────────────────────────────
    def generate_otp(self) -> str:
        """Returns a 6-digit random string."""
        return "".join(random.choices(string.digits, k=6))

    # ── Rate Limiting ────────────────────────────────────
    def _check_rate_limit(self, phone: str) -> None:
        """Check if phone has exceeded OTP request rate limit.

        Raises HTTPException 429 if rate limit exceeded.
        """
        import time
        now = time.time()
        cutoff = now - RATE_LIMIT_WINDOW

        # Clean old entries
        if phone in _otp_rate_limit:
            _otp_rate_limit[phone] = [
                t for t in _otp_rate_limit[phone] if t > cutoff
            ]
        else:
            _otp_rate_limit[phone] = []

        if len(_otp_rate_limit[phone]) >= RATE_LIMIT_MAX_REQUESTS:
            remaining = int(_otp_rate_limit[phone][0] + RATE_LIMIT_WINDOW - now)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many OTP requests. Please wait {remaining} seconds.",
            )

        _otp_rate_limit[phone].append(now)

    # ── Send OTP ─────────────────────────────────────────
    async def send_otp(self, phone: str) -> dict[str, Any]:
        """Generate OTP and store in Supabase otp_codes table."""
        # 1. Rate limit check
        self._check_rate_limit(phone)

        async with httpx.AsyncClient(timeout=15.0) as client:
            # 2. Delete any previous unused OTPs for this phone
            try:
                await client.delete(
                    f"{self.base_url}/otp_codes?phone=eq.{quote(phone, safe='')}&used=eq.false",
                    headers=self.headers,
                )
            except Exception as e:
                logger.warning(f"Failed to cleanup old OTPs for {phone}: {e}")

            # 3. Generate new code and expiry
            code = self.generate_otp()
            expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()

            # 4. Store in database
            try:
                res = await client.post(
                    f"{self.base_url}/otp_codes",
                    headers={**self.headers, "Prefer": "return=minimal"},
                    json={
                        "phone": phone,
                        "code": code,
                        "expires_at": expires_at,
                        "used": False,
                    },
                )
                res.raise_for_status()
            except httpx.HTTPStatusError as e:
                logger.error(f"Failed to insert OTP for {phone}: {e.response.status_code} {e.response.text}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to generate verification code",
                )
            except Exception as e:
                logger.error(f"Failed to insert OTP for {phone}: {e}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to generate verification code",
                )

        # 5. In DEV: print the OTP to console and write to file
        try:
            print(f"\n[{datetime.now().isoformat()}] [DEV OTP] for {phone}: {code}\n")
            with open("otp.txt", "w") as f:
                f.write(code)
        except Exception as e:
            logger.warning(f"Failed to log OTP to console/file: {e}")
        
        logger.info(f"OTP generated for {phone[:6]}***")

        # PROD TODO: plug in SMS gateway (Msg91, TextLocal, Twilio, etc.) here

        return {"message": "OTP sent", "expires_in": 600}

    # ── Verify OTP ───────────────────────────────────────
    async def verify_otp(self, phone: str, code: str) -> dict[str, Any]:
        """Verify OTP, mark used, and issue JWT."""
        now = datetime.now(timezone.utc).isoformat()

        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Query otp_codes for valid, unused, unexpired code
            try:
                res = await client.get(
                    f"{self.base_url}/otp_codes"
                    f"?phone=eq.{quote(phone, safe='')}&code=eq.{code}&used=eq.false"
                    f"&expires_at=gte.{quote(now, safe='')}&order=created_at.desc&limit=1",
                    headers=self.headers,
                )
                res.raise_for_status()
                data = res.json()
            except httpx.HTTPStatusError as e:
                logger.error(f"Failed to query OTP for {phone}: {e.response.status_code}")
                raise HTTPException(status_code=500, detail="Internal server error")
            except Exception as e:
                logger.error(f"Failed to query OTP for {phone}: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")

            if not data:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid or expired code. Please try again or request a new one.",
                )

            otp_record = data[0]

            # 2. Mark OTP as used IMMEDIATELY to prevent reuse
            try:
                mark_res = await client.patch(
                    f"{self.base_url}/otp_codes?id=eq.{otp_record['id']}",
                    headers={**self.headers, "Prefer": "return=minimal"},
                    json={"used": True},
                )
                mark_res.raise_for_status()
            except Exception as e:
                logger.warning(f"Failed to mark OTP {otp_record['id']} as used: {e}")
                # Continue anyway — the OTP was valid

            # 3. Check if profile exists (try both +prefix and stripped)
            phone_stripped = phone.lstrip("+")
            try:
                profile_res = await client.get(
                    f"{self.base_url}/profiles?select=id,role,full_name,phone"
                    f"&or=(phone.eq.{quote(phone, safe='')},phone.eq.{quote(phone_stripped, safe='')})",
                    headers=self.headers,
                )
                profile_res.raise_for_status()
                profile_data = profile_res.json()
            except Exception as e:
                logger.error(f"Failed to query profile for {phone}: {e}")
                raise HTTPException(status_code=500, detail="Failed to query user profile")

        if profile_data:
            profile = profile_data[0]
            token = self.issue_jwt(user_id=profile["id"], phone=phone, role=profile["role"])
            return {"token": token, "is_new_user": False, "role": profile["role"]}
        else:
            # Issue temp JWT for new user registration
            token = self.issue_temp_jwt(phone=phone)
            return {"token": token, "is_new_user": True, "role": None}

    # ── JWT Issuance ─────────────────────────────────────
    def issue_jwt(self, user_id: str, phone: str, role: str) -> str:
        """Sign JWT with DERMAI_JWT_SECRET (HS256). Expires in 7 days."""
        now = datetime.now(timezone.utc)
        payload = {
            "sub": user_id,
            "phone": phone,
            "role": role,
            "iat": now,
            "exp": now + timedelta(days=7),
        }
        return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")

    def issue_temp_jwt(self, phone: str) -> str:
        """Sign a temporary JWT for registration. Expires in 1 hour."""
        now = datetime.now(timezone.utc)
        payload = {
            "phone": phone,
            "is_new_user": True,
            "iat": now,
            "exp": now + timedelta(hours=1),
        }
        return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")

    # ── JWT Decoding ─────────────────────────────────────
    def decode_jwt(self, token: str) -> dict[str, Any]:
        """Verify JWT signature and return payload."""
        try:
            payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
            return payload
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has expired",
            )
        except jwt.InvalidTokenError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid token: {str(e)}",
            )

    # ── Profile Operations (httpx REST) ──────────────────
    async def get_profile(self, user_id: str) -> dict[str, Any] | None:
        """Fetch profile by ID."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.get(
                    f"{self.base_url}/profiles?select=id,role,phone,full_name,avatar_url&id=eq.{user_id}",
                    headers=self.headers,
                )
                res.raise_for_status()
                data = res.json()
                if data:
                    return data[0]
            return None
        except Exception:
            return None

    async def get_or_create_auth_user(self, phone: str) -> str:
        """Get existing GoTrue user or create one for the given phone.

        Since we use custom JWTs (not Supabase Auth sessions), we only need
        a GoTrue user so the profiles FK (id -> auth.users) is satisfied.
        """
        phone_stripped = phone.lstrip("+")
        admin_url = self.base_url.replace("/rest/v1", "/auth/v1/admin/users")

        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. Try to find existing GoTrue user by phone
            list_res = await client.get(admin_url, headers=self.headers)
            if not list_res.is_error:
                users_data = list_res.json().get("users", [])
                for u in users_data:
                    u_phone = (u.get("phone") or "").lstrip("+")
                    if u_phone == phone_stripped:
                        return u["id"]

            # 2. No existing user — create one
            res = await client.post(
                admin_url,
                headers=self.headers,
                json={
                    "phone": phone,
                    "phone_confirm": True,
                    "password": f"{self.generate_otp()}Secr3t!",
                },
            )
            data = res.json()
            if not res.is_error:
                return data["id"]

            # 3. Race condition: user was created between our list and create
            if data.get("error_code") == "phone_exists":
                list_res2 = await client.get(admin_url, headers=self.headers)
                if not list_res2.is_error:
                    for u in list_res2.json().get("users", []):
                        u_phone = (u.get("phone") or "").lstrip("+")
                        if u_phone == phone_stripped:
                            return u["id"]

            logger.error(f"Failed to create/get auth user for {phone}: {data}")
            raise HTTPException(status_code=500, detail="Failed to initialize user in auth tracking")

    # ── Admin Operations (httpx REST) ────────────────────
    async def list_profiles(self) -> list[dict[str, Any]]:
        """Fetch all profiles (Admin only)."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.get(
                f"{self.base_url}/profiles?select=*,doctors(*)",
                headers=self.headers,
            )
            res.raise_for_status()
            return res.json()

    async def delete_user(self, user_id: str) -> bool:
        """Delete a user from GoTrue (cascades to profiles)."""
        admin_url = self.base_url.replace("/rest/v1", f"/auth/v1/admin/users/{user_id}")
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.delete(admin_url, headers=self.headers)
            return not res.is_error

    async def update_profile_admin(self, user_id: str, data: dict[str, Any]) -> dict[str, Any]:
        """Update any profile field (Admin only)."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.patch(
                f"{self.base_url}/profiles?id=eq.{user_id}",
                headers={**self.headers, "Prefer": "return=representation"},
                json=data,
            )
            res.raise_for_status()
            return res.json()[0]

    async def create_profile(
        self, user_id: str, phone: str, full_name: str, role: str, avatar_url: str | None = None
    ) -> dict[str, Any]:
        """Create or update a profile row via REST API.

        Uses UPSERT (on-conflict-merge) because the `on_auth_user_created`
        trigger may have already inserted a skeleton profile.
        """
        async with httpx.AsyncClient(timeout=15.0) as client:
            payload = {
                "id": user_id,
                "phone": phone,
                "full_name": full_name,
                "role": role,
            }
            if avatar_url:
                payload["avatar_url"] = avatar_url
            res = await client.post(
                f"{self.base_url}/profiles",
                headers={
                    **self.headers,
                    "Prefer": "return=representation,resolution=merge-duplicates",
                },
                json=payload,
            )
            res.raise_for_status()
            data = res.json()
            return data[0] if data else {"id": user_id, "role": role}

    async def create_doctor(
        self,
        user_id: str,
        specialization: str = "Dermatology",
        clinic_name: str | None = None,
        clinic_address: str | None = None,
        city: str | None = None,
        experience_years: int | None = None,
        bio: str | None = None,
        is_verified: bool = True,
    ) -> None:
        """Create a doctor record via REST API."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            payload: dict[str, Any] = {
                "id": user_id,
                "specialization": specialization,
                "is_verified": is_verified,
            }
            if clinic_name:
                payload["clinic_name"] = clinic_name
            if clinic_address:
                payload["clinic_address"] = clinic_address
            if city:
                payload["city"] = city
            if experience_years is not None:
                payload["experience_years"] = experience_years
            if bio:
                payload["bio"] = bio

            res = await client.post(
                f"{self.base_url}/doctors",
                headers={**self.headers, "Prefer": "return=minimal"},
                json=payload,
            )
            res.raise_for_status()
        logger.info(f"Doctor record created for {user_id}")

    async def update_doctor_admin(
        self,
        doctor_id: str,
        profile_data: dict[str, Any],
        doctor_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Update doctor's profile and doctor details."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            if profile_data:
                prof_res = await client.patch(
                    f"{self.base_url}/profiles?id=eq.{doctor_id}",
                    headers={**self.headers, "Prefer": "return=representation"},
                    json=profile_data,
                )
                prof_res.raise_for_status()
            if doctor_data:
                doc_res = await client.patch(
                    f"{self.base_url}/doctors?id=eq.{doctor_id}",
                    headers={**self.headers, "Prefer": "return=representation"},
                    json=doctor_data,
                )
                doc_res.raise_for_status()
            
            res = await client.get(
                f"{self.base_url}/profiles?select=*,doctors(*)&id=eq.{doctor_id}",
                headers=self.headers,
            )
            res.raise_for_status()
            return res.json()[0]

