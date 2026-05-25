"""
DermAI — Admin Routes

POST /admin/create-doctor  → Admin creates a new doctor account
GET  /admin/users          → List all users and doctors
DELETE /admin/user/{id}    → Delete a user/doctor account
PATCH  /admin/user/{id}    → Update user profile details
"""
import logging
import uuid
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException, Request, Depends, status
from pydantic import BaseModel, constr

from api.auth.otp_service import AuthService

logger = logging.getLogger("dermai.routers.admin")
router = APIRouter(prefix="/admin", tags=["admin"])

auth_service = AuthService()

# ── Dependencies ──────────────────────────────────────────
async def get_current_admin(request: Request):
    """Dependency to ensure the user is an authenticated Admin."""
    token = request.cookies.get("dermai_token")
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    try:
        payload = auth_service.decode_jwt(token)
        if payload.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Admin privileges required")
        return payload
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid session: {str(e)}")

# ── Schemas ──────────────────────────────────────────────
class CreateDoctorRequest(BaseModel):
    phone: constr(min_length=6, max_length=15, pattern=r"^\+\d+$") # type: ignore
    full_name: str
    specialization: str = "Dermatology"
    clinic_name: Optional[str] = None
    clinic_address: Optional[str] = None
    city: Optional[str] = None
    experience_years: Optional[int] = 0
    bio: Optional[str] = None
    avatar_url: Optional[str] = None

class UpdateUserRequest(BaseModel):
    full_name: Optional[str] = None
    role: Optional[str] = None
    phone: Optional[str] = None

class UpdateDoctorRequest(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    avatar_url: Optional[str] = None
    specialization: Optional[str] = None
    clinic_name: Optional[str] = None
    clinic_address: Optional[str] = None
    city: Optional[str] = None
    experience_years: Optional[int] = None
    bio: Optional[str] = None

# ── Routes ───────────────────────────────────────────────

@router.get("/users", response_model=List[Dict[str, Any]])
async def list_users(admin=Depends(get_current_admin)):
    """List all user profiles and associated doctor data."""
    try:
        return await auth_service.list_profiles()
    except Exception as e:
        logger.error(f"Failed to list profiles: {e}")
        raise HTTPException(status_code=500, detail="Database error")

@router.post("/create-doctor", status_code=status.HTTP_201_CREATED)
async def create_doctor(req: CreateDoctorRequest, admin=Depends(get_current_admin)):
    """Admin manually creates a doctor account."""
    try:
        # 1. Create auth user
        new_id = await auth_service.get_or_create_auth_user(req.phone)
        
        # 2. Create profile as 'doctor'
        await auth_service.create_profile(
            user_id=new_id,
            phone=req.phone,
            full_name=req.full_name,
            role="doctor",
            avatar_url=req.avatar_url
        )
        
        # 3. Create doctor record
        await auth_service.create_doctor(
            user_id=new_id,
            specialization=req.specialization,
            clinic_name=req.clinic_name,
            clinic_address=req.clinic_address,
            city=req.city,
            experience_years=req.experience_years,
            bio=req.bio,
            is_verified=True
        )
        
        logger.info(f"Admin {admin['sub']} created doctor account for {req.phone}")
        return {"message": "Doctor account created successfully", "user_id": new_id}
        
    except Exception as e:
        logger.error(f"Doctor creation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.patch("/doctor/{doctor_id}")
async def update_doctor(doctor_id: str, req: UpdateDoctorRequest, admin=Depends(get_current_admin)):
    """Admin updates doctor's profile and doctor details."""
    profile_fields = ["full_name", "phone", "avatar_url"]
    doctor_fields = ["specialization", "clinic_name", "clinic_address", "city", "experience_years", "bio"]
    
    profile_data = {k: v for k, v in req.model_dump().items() if k in profile_fields and v is not None}
    doctor_data = {k: v for k, v in req.model_dump().items() if k in doctor_fields and v is not None}
    
    try:
        updated = await auth_service.update_doctor_admin(doctor_id, profile_data, doctor_data)
        return updated
    except Exception as e:
        logger.error(f"Doctor update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/user/{user_id}")
async def delete_user(user_id: str, admin=Depends(get_current_admin)):
    """Admin deletes a user/doctor."""
    # Prevent self-deletion
    if user_id == admin.get("sub"):
        raise HTTPException(status_code=400, detail="Admins cannot delete their own accounts")
        
    success = await auth_service.delete_user(user_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete user")
    
    return {"message": "User deleted successfully"}

@router.patch("/user/{user_id}")
async def update_user(user_id: str, req: UpdateUserRequest, admin=Depends(get_current_admin)):
    """Admin updates user profile."""
    update_data = {k: v for k, v in req.dict().items() if v is not None}
    if not update_data:
        raise HTTPException(status_code=400, detail="No fields to update")
        
    try:
        updated = await auth_service.update_profile_admin(user_id, update_data)
        return updated
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
