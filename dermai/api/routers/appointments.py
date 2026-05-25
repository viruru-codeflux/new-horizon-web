"""DermAI API — Appointments Router."""
from fastapi import APIRouter, Depends, Query, Request
from typing import Any
from typing import List, Optional
from api.middleware.auth import RequireAuth
from api.models.appointment_schemas import DoctorResponse, AppointmentCreate, AppointmentResponse, AppointmentUpdate
from api.services.appointment_service import AppointmentService

router = APIRouter(prefix="/appointments", tags=["appointments"])

def get_appointment_service(request: Request) -> AppointmentService:
    token = request.cookies.get("dermai_token", "")
    return AppointmentService(token)

@router.get("", response_model=List[DoctorResponse])
async def list_doctors(
    city: Optional[str] = Query(None),
    specialization: Optional[str] = Query(None),
    service: AppointmentService = Depends(get_appointment_service),
    user: dict[str, Any] = Depends(RequireAuth)
):
    """List available verified doctors."""
    return await service.get_doctors(city, specialization)

@router.get("/my", response_model=List[AppointmentResponse])
async def get_my_appointments(
    service: AppointmentService = Depends(get_appointment_service),
    user: dict[str, Any] = Depends(RequireAuth)
):
    """Get appointments for the current user (patient or doctor)."""
    return await service.get_my_appointments(user["id"])

@router.get("/doctors/{doctor_id}", response_model=DoctorResponse)
async def get_doctor_details(
    doctor_id: str,
    service: AppointmentService = Depends(get_appointment_service),
    user: dict[str, Any] = Depends(RequireAuth)
):
    """Get detailed information and availability for a specific doctor."""
    return await service.get_doctor(doctor_id)

@router.post("", response_model=AppointmentResponse)
async def create_booking(
    req: AppointmentCreate,
    service: AppointmentService = Depends(get_appointment_service),
    user: dict[str, Any] = Depends(RequireAuth)
):
    """Book a new appointment slot."""
    return await service.create_appointment(user["id"], req.model_dump())

@router.patch("/{appointment_id}", response_model=AppointmentResponse)
async def update_booking(
    appointment_id: str,
    req: AppointmentUpdate,
    service: AppointmentService = Depends(get_appointment_service),
    user: dict[str, Any] = Depends(RequireAuth)
):
    """Update or cancel an appointment."""
    return await service.update_appointment(appointment_id, req.model_dump(exclude_unset=True))
