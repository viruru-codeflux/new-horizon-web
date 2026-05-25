"""
DermAI — Doctor Routes

GET    /api/v1/doctor/dashboard                  → Aggregate stats
GET    /api/v1/doctor/appointments                → Doctor's appointments
PATCH  /api/v1/doctor/appointments/{id}           → Confirm / cancel / complete
GET    /api/v1/doctor/patients                    → Patients list
GET    /api/v1/doctor/patients/{patient_id}/analyses → Patient's analyses
POST   /api/v1/doctor/feedback                    → Submit feedback on analysis
GET    /api/v1/doctor/profile                     → Get own doctor profile
PATCH  /api/v1/doctor/profile                     → Update doctor profile
"""
import logging
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from api.auth.otp_service import AuthService
from api.config import settings
from api.middleware.auth import RequireDoctor

logger = logging.getLogger("dermai.routers.doctor")
router = APIRouter(prefix="/doctor", tags=["doctor"])

auth_service = AuthService()

# ── Helpers ─────────────────────────────────────────────
def _supa_headers():
    return {
        "apikey": settings.supabase_service_key,
        "Authorization": f"Bearer {settings.supabase_service_key}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

BASE = lambda: f"{settings.supabase_url}/rest/v1"


# ── Schemas ─────────────────────────────────────────────
class AppointmentStatusUpdate(BaseModel):
    status: str  # confirmed | cancelled | completed


class FeedbackCreate(BaseModel):
    analysis_id: str
    correct_diagnosis: str
    confidence: int = 80  # 0-100
    notes: Optional[str] = None


class DoctorProfileUpdate(BaseModel):
    bio: Optional[str] = None
    clinic_name: Optional[str] = None
    clinic_address: Optional[str] = None
    city: Optional[str] = None
    available_slots: Optional[List[str]] = None


# ── Routes ──────────────────────────────────────────────

@router.get("/dashboard")
async def doctor_dashboard(doctor: dict = Depends(RequireDoctor)):
    """Aggregate stats for the doctor dashboard."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        # 1. Count appointments by status
        appt_res = await client.get(
            f"{base}/appointments?doctor_id=eq.{doctor_id}&select=id,status,slot_time",
            headers=headers,
        )
        appointments = appt_res.json() if appt_res.is_success else []

        total_appointments = len(appointments)
        pending = sum(1 for a in appointments if a["status"] == "pending")
        confirmed = sum(1 for a in appointments if a["status"] == "confirmed")
        completed = sum(1 for a in appointments if a["status"] == "completed")

        # Today's appointments
        from datetime import date, datetime, timezone
        today_str = date.today().isoformat()
        today_appts = [a for a in appointments if a["slot_time"][:10] == today_str]

        # Unique patients
        patient_ids_res = await client.get(
            f"{base}/appointments?doctor_id=eq.{doctor_id}&select=patient_id",
            headers=headers,
        )
        patient_ids = set()
        if patient_ids_res.is_success:
            for a in patient_ids_res.json():
                patient_ids.add(a["patient_id"])

        # Feedback count
        fb_res = await client.get(
            f"{base}/feedback?doctor_id=eq.{doctor_id}&select=id",
            headers=headers,
        )
        feedback_count = len(fb_res.json()) if fb_res.is_success else 0

        # Doctor rating
        doc_res = await client.get(
            f"{base}/doctors?id=eq.{doctor_id}&select=rating",
            headers=headers,
        )
        rating = 0.0
        if doc_res.is_success and doc_res.json():
            rating = doc_res.json()[0].get("rating", 0.0)

    return {
        "total_patients": len(patient_ids),
        "total_appointments": total_appointments,
        "today_appointments": len(today_appts),
        "pending": pending,
        "confirmed": confirmed,
        "completed": completed,
        "feedback_given": feedback_count,
        "rating": float(rating),
        "upcoming": sorted(
            [a for a in appointments if a["status"] in ("pending", "confirmed")],
            key=lambda x: x["slot_time"],
        )[:5],
    }


@router.get("/appointments")
async def doctor_appointments(
    status_filter: Optional[str] = None,
    doctor: dict = Depends(RequireDoctor),
):
    """All appointments for the logged-in doctor."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    url = (
        f"{base}/appointments?doctor_id=eq.{doctor_id}"
        f"&select=*,patient:profiles!appointments_patient_id_fkey(full_name,phone,avatar_url)"
        f"&order=slot_time.desc"
    )
    if status_filter:
        url += f"&status=eq.{status_filter}"

    async with httpx.AsyncClient() as client:
        res = await client.get(url, headers=headers)
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)
        data = res.json()

    # Flatten patient join
    for a in data:
        pat = a.pop("patient", {}) or {}
        a["patient_name"] = pat.get("full_name")
        a["patient_phone"] = pat.get("phone")
        a["patient_avatar"] = pat.get("avatar_url")

    return data


@router.patch("/appointments/{appointment_id}")
async def update_appointment_status(
    appointment_id: str,
    req: AppointmentStatusUpdate,
    doctor: dict = Depends(RequireDoctor),
):
    """Doctor confirms, cancels, or completes an appointment."""
    if req.status not in ("confirmed", "cancelled", "completed"):
        raise HTTPException(status_code=400, detail="Invalid status value")

    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        res = await client.patch(
            f"{base}/appointments?id=eq.{appointment_id}&doctor_id=eq.{doctor_id}",
            headers=headers,
            json={"status": req.status},
        )
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)
        data = res.json()

    return data[0] if data else {"message": "Updated"}


@router.get("/patients")
async def doctor_patients(doctor: dict = Depends(RequireDoctor)):
    """Unique patients who have appointments with this doctor."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        # Get all appointments with patient profiles
        res = await client.get(
            f"{base}/appointments?doctor_id=eq.{doctor_id}"
            f"&select=patient_id,status,slot_time,patient:profiles!appointments_patient_id_fkey(id,full_name,phone,avatar_url)"
            f"&order=slot_time.desc",
            headers=headers,
        )
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)
        appointments = res.json()

    # Group by patient
    patients_map: Dict[str, Dict[str, Any]] = {}
    for a in appointments:
        pid = a["patient_id"]
        pat = a.pop("patient", {}) or {}
        if pid not in patients_map:
            patients_map[pid] = {
                "id": pid,
                "full_name": pat.get("full_name"),
                "phone": pat.get("phone"),
                "avatar_url": pat.get("avatar_url"),
                "total_appointments": 0,
                "last_appointment": a["slot_time"],
                "statuses": [],
            }
        patients_map[pid]["total_appointments"] += 1
        patients_map[pid]["statuses"].append(a["status"])

    return list(patients_map.values())


@router.get("/patients/{patient_id}/analyses")
async def patient_analyses(patient_id: str, doctor: dict = Depends(RequireDoctor)):
    """Get all analyses for a specific patient (must have appointment with this doctor)."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        # Verify doctor has appointment with this patient
        verify_res = await client.get(
            f"{base}/appointments?doctor_id=eq.{doctor_id}&patient_id=eq.{patient_id}&select=id&limit=1",
            headers=headers,
        )
        if not verify_res.is_success or not verify_res.json():
            raise HTTPException(status_code=403, detail="No appointment relationship with this patient")

        # Fetch analyses
        res = await client.get(
            f"{base}/analysis_records?user_id=eq.{patient_id}&select=*&order=created_at.desc",
            headers=headers,
        )
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)

    return res.json()


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def submit_feedback(req: FeedbackCreate, doctor: dict = Depends(RequireDoctor)):
    """Submit feedback / correction on an analysis."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        res = await client.post(
            f"{base}/feedback",
            headers=headers,
            json={
                "analysis_id": req.analysis_id,
                "doctor_id": doctor_id,
                "correction": f"Diagnosis: {req.correct_diagnosis} | Confidence: {req.confidence}% | Notes: {req.notes or 'N/A'}",
            },
        )
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)
        data = res.json()

    return data[0] if data else {"message": "Feedback submitted"}


@router.get("/profile")
async def get_doctor_profile(doctor: dict = Depends(RequireDoctor)):
    """Get the logged-in doctor's full profile."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    async with httpx.AsyncClient() as client:
        res = await client.get(
            f"{base}/doctors?id=eq.{doctor_id}&select=*,profiles(full_name,phone,avatar_url)",
            headers=headers,
        )
        if not res.is_success or not res.json():
            raise HTTPException(status_code=404, detail="Doctor profile not found")
        data = res.json()[0]
        prof = data.pop("profiles", {}) or {}
        data["full_name"] = prof.get("full_name")
        data["phone"] = prof.get("phone")
        data["avatar_url"] = prof.get("avatar_url")

    return data


@router.patch("/profile")
async def update_doctor_profile(req: DoctorProfileUpdate, doctor: dict = Depends(RequireDoctor)):
    """Update doctor profile fields."""
    doctor_id = doctor["id"]
    headers = _supa_headers()
    base = BASE()

    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No fields to update")

    async with httpx.AsyncClient() as client:
        res = await client.patch(
            f"{base}/doctors?id=eq.{doctor_id}",
            headers=headers,
            json=updates,
        )
        if not res.is_success:
            raise HTTPException(status_code=res.status_code, detail=res.text)
        data = res.json()

    return data[0] if data else {"message": "Profile updated"}
