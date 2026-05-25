"""DermAI API — Appointment Schemas."""
from pydantic import BaseModel, ConfigDict
from typing import Optional, List, Any
from datetime import datetime

class DoctorResponse(BaseModel):
    id: str
    specialization: str
    clinic_name: Optional[str] = None
    clinic_address: Optional[str] = None
    city: Optional[str] = None
    experience_years: int
    rating: float
    is_verified: bool
    bio: Optional[str] = None
    available_slots: List[str] = []
    
    # We might join profile info
    full_name: Optional[str] = None
    avatar_url: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)

class AppointmentCreate(BaseModel):
    doctor_id: str
    slot_time: datetime
    notes: Optional[str] = None

class AppointmentUpdate(BaseModel):
    status: Optional[str] = None
    notes: Optional[str] = None

class AppointmentResponse(BaseModel):
    id: str
    patient_id: str
    doctor_id: str
    slot_time: datetime
    status: str
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    
    # Optional joined fields
    doctor_name: Optional[str] = None
    clinic_address: Optional[str] = None
    patient_name: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)
