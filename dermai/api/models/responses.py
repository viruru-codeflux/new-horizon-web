"""DermAI API — Pydantic Response Models."""
from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime

class ClassPrediction(BaseModel):
    class_name: str
    probability: float
    risk_category: str = "unknown"

class UncertaintyInfo(BaseModel):
    total: float
    epistemic: float
    aleatoric: float
    level: str  # LOW/MEDIUM/HIGH/ABSTAIN
    should_abstain: bool

class ABCDEInfo(BaseModel):
    asymmetry: float
    border: float
    color: float
    diameter_mm: float
    risk_level: str
    concerning: list[str]

class SimilarCaseInfo(BaseModel):
    similarity: float
    predicted_class: str

class AnalysisResponse(BaseModel):
    analysis_id: str
    timestamp: datetime
    predictions: list[ClassPrediction]
    risk_level: str  # GREEN/YELLOW/ORANGE/RED
    uncertainty: UncertaintyInfo
    abcde: Optional[ABCDEInfo] = None
    gradcam_url: Optional[str] = None
    similar_cases: list[SimilarCaseInfo] = []
    explanation: str = ""
    next_steps: list[str] = []
    processing_time_ms: float
    model_version: str
    disclaimer: str = "This is an AI-assisted analysis and NOT a medical diagnosis. Please consult a qualified dermatologist."

class HistoryItem(BaseModel):
    analysis_id: str; timestamp: datetime; top_prediction: str
    confidence: float; risk_level: str

class HistoryResponse(BaseModel):
    user_id: str; analyses: list[HistoryItem]; total: int

class ProgressionAlert(BaseModel):
    alert_type: str; message: str; severity: str

class TrackResponse(BaseModel):
    tracked: bool; progression_alerts: list[ProgressionAlert] = []

class HealthResponse(BaseModel):
    status: str; model_loaded: bool; version: str
    gpu_available: bool; cache_connected: bool

class ErrorResponse(BaseModel):
    error: str; detail: str; status_code: int
