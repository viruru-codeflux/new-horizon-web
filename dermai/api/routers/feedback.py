"""DermAI API — Feedback Router (doctor corrections)."""
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from api.database.session import get_db
from api.database import crud
from api.models.requests import FeedbackRequest

router = APIRouter(prefix="/doctor", tags=["feedback"])

@router.post("/feedback")
async def submit_feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    """Accept doctor corrections for retraining."""
    analysis = crud.get_analysis(db, req.analysis_id)
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    fb = crud.create_feedback(db, analysis_id=req.analysis_id, doctor_id=req.doctor_id,
                              correct_diagnosis=req.correct_diagnosis, confidence=req.confidence, notes=req.notes)
    return {"status": "recorded", "feedback_id": fb.id, "message": "Thank you. This will improve future predictions."}
