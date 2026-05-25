"""
DermAI — Auth Routes

POST /auth/send-otp     → Generate and send OTP
POST /auth/verify-otp   → Verify OTP and issue JWT cookie
POST /auth/register     → Complete new user registration
POST /auth/logout       → Clear JWT cookie
GET  /auth/me           → Return current authenticated user
"""
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, constr

from api.auth.otp_service import AuthService

logger = logging.getLogger("dermai.routers.auth")
router = APIRouter(prefix="/auth", tags=["auth"])

auth_service = AuthService()

# ── Cookie config ────────────────────────────────────────
COOKIE_NAME = "dermai_token"
COOKIE_MAX_AGE_7D = 7 * 24 * 3600   # 7 days
COOKIE_MAX_AGE_1H = 3600             # 1 hour (temp JWT)


# ── Schemas ──────────────────────────────────────────────
class SendOtpRequest(BaseModel):
    phone: constr(min_length=6, max_length=15, pattern=r"^\+\d+$")  # type: ignore


class VerifyOtpRequest(BaseModel):
    phone: str
    code: constr(min_length=6, max_length=6)  # type: ignore


class RegisterRequest(BaseModel):
    full_name: str
    role: str  # "user" or "doctor"
    specialization: Optional[str] = None
    clinic_name: Optional[str] = None
    city: Optional[str] = None
    experience_years: Optional[int] = None


# ── Routes ───────────────────────────────────────────────

@router.post("/send-otp")
async def send_otp(request: SendOtpRequest):
    """Generate and send OTP to the given phone number."""
    return await auth_service.send_otp(request.phone)


@router.post("/verify-otp")
async def verify_otp(request: VerifyOtpRequest, response: Response):
    """Verify OTP and issue JWT cookie."""
    result = await auth_service.verify_otp(request.phone, request.code)

    # Set JWT as httpOnly cookie
    response.set_cookie(
        key=COOKIE_NAME,
        value=result["token"],
        httponly=True,
        secure=False,  # Set to True in PROD (HTTPS)
        samesite="lax",
        path="/",
        max_age=COOKIE_MAX_AGE_7D if not result["is_new_user"] else COOKIE_MAX_AGE_1H,
    )

    return {
        "is_new_user": result["is_new_user"],
        "role": result.get("role"),
    }


@router.post("/register")
async def register(req: RegisterRequest, request: Request, response: Response):
    """Complete registration using temporary JWT."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")

    payload = auth_service.decode_jwt(token)
    if not payload.get("is_new_user"):
        raise HTTPException(status_code=400, detail="Not a new user registration token")

    phone = payload.get("phone")
    if not phone:
        raise HTTPException(status_code=400, detail="Invalid token payload")

    if req.role not in ("user", "admin"):
        raise HTTPException(
            status_code=400, 
            detail="Public registration is not allowed for the 'doctor' role. Medical accounts must be created by an Admin."
        )

    # Ensure user exists in auth.users and use exactly that UUID
    try:
        new_id = await auth_service.get_or_create_auth_user(phone)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to initialize auth user for {phone}: {e}")
        raise HTTPException(status_code=500, detail=f"Auth user creation failed: {str(e)}")

    # Create profile via httpx REST
    try:
        await auth_service.create_profile(
            user_id=new_id,
            phone=phone,
            full_name=req.full_name,
            role=req.role,
        )

        # If doctor, also create doctor record
        if req.role == "doctor":
            await auth_service.create_doctor(
                user_id=new_id,
                specialization=req.specialization or "Dermatology",
                clinic_name=req.clinic_name,
                city=req.city,
                experience_years=req.experience_years,
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Profile/Doctor creation failed for {phone} (user_id={new_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Profile creation failed: {str(e)}")

    # Issue final JWT with role claim
    final_token = auth_service.issue_jwt(user_id=new_id, phone=phone, role=req.role)

    response.set_cookie(
        key=COOKIE_NAME,
        value=final_token,
        httponly=True,
        secure=False,  # Set to True in PROD
        samesite="lax",
        path="/",
        max_age=COOKIE_MAX_AGE_7D,
    )

    return {"message": "Profile created", "role": req.role}


@router.post("/logout")
async def logout(response: Response):
    """Clear JWT cookie."""
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=False,  # Match set_cookie — set True in PROD
    )
    return {"message": "Logged out successfully"}


@router.get("/me")
async def get_me(request: Request):
    """Return current authenticated user from JWT cookie."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    payload = auth_service.decode_jwt(token)

    # If this is a temp JWT (new user), return limited info
    if payload.get("is_new_user"):
        return {
            "user": None,
            "is_new_user": True,
            "phone": payload.get("phone"),
            "role": None,
            "is_authenticated": True,
        }

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token")

    # Fetch full profile
    profile = await auth_service.get_profile(user_id)

    return {
        "user": profile,
        "is_new_user": False,
        "phone": payload.get("phone"),
        "role": payload.get("role"),
        "is_authenticated": True,
    }
