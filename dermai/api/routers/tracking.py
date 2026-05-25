"""DermAI API — Tracking & History Router."""
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from api.database.session import get_db
from api.database import crud
from api.middleware.auth import RequireUser

router = APIRouter(prefix="/history", tags=["history"])

class TrackRequest(BaseModel):
    analysis_id: str
    notes: str = ""

@router.post("/track")
async def track_analysis(body: TrackRequest, user=Depends(RequireUser), db=Depends(get_db)):
    """Save an analysis to user's tracked history (called by Track Progress button)."""
    record = crud.get_analysis(db, body.analysis_id)
    if not record:
        raise HTTPException(404, "Analysis not found")
    if record.user_id != user['id']:
        raise HTTPException(403, "You don't own this analysis")

    # Mark as tracked (add notes, set tracked=True)
    crud.update_analysis(db, body.analysis_id, {
        "notes": body.notes,
        "is_tracked": True
    })
    return {"success": True, "analysis_id": body.analysis_id}

@router.get("")
async def get_history(
    limit: int = 20,
    offset: int = 0,
    user=Depends(RequireUser),
    db=Depends(get_db)
):
    """Get user's analysis history, newest first."""
    from sqlalchemy import func
    from api.database.models import Analysis

    records = crud.get_user_analyses(db, user['id'], limit=limit, offset=offset)
    total = db.query(func.count(Analysis.id)).filter(Analysis.user_id == user['id']).scalar() or 0
    
    return {
        "user_id": user['id'],
        "analyses": records,
        "total": total
    }
