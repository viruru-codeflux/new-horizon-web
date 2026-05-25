"""DermAI API — Pydantic Request Models."""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field

class AnalysisMetadata(BaseModel):
    patient_id: Optional[str] = None
    notes: Optional[str] = None
    body_location: Optional[str] = None
    duration: Optional[str] = None
    skin_tone: Optional[str] = None

class FeedbackRequest(BaseModel):
    analysis_id: str
    doctor_id: str
    correct_diagnosis: str
    confidence: float = Field(ge=0, le=1)
    notes: Optional[str] = None

class TrackRequest(BaseModel):
    analysis_id: str
    user_id: Optional[str] = None
    notes: Optional[str] = None

class DoctorSearchRequest(BaseModel):
    latitude: float
    longitude: float
    radius_km: float = 25.0
    specialty: str = "dermatology"
