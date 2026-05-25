"""DermAI API — CRUD Operations."""
from __future__ import annotations
from typing import Optional
from sqlalchemy.orm import Session
from api.database.models import Analysis, Feedback, UserHistory
import uuid

def create_analysis(db: Session, **kwargs) -> Analysis:
    if "id" not in kwargs:
        kwargs["id"] = str(uuid.uuid4())
    a = Analysis(**kwargs)
    db.add(a); db.commit(); db.refresh(a); return a

def get_analysis(db: Session, analysis_id: str) -> Optional[Analysis]:
    return db.query(Analysis).filter(Analysis.id == analysis_id).first()

def get_user_history(db: Session, user_id: str, limit: int = 50, offset: int = 0) -> list[Analysis]:
    return db.query(Analysis).filter(Analysis.user_id == user_id).order_by(Analysis.timestamp.desc()).offset(offset).limit(limit).all()

def create_feedback(db: Session, **kwargs) -> Feedback:
    f = Feedback(id=str(uuid.uuid4()), **kwargs)
    db.add(f); db.commit(); db.refresh(f); return f

def get_feedback_for_analysis(db: Session, analysis_id: str) -> list[Feedback]:
    return db.query(Feedback).filter(Feedback.analysis_id == analysis_id).all()

def track_analysis(db: Session, user_id: str, analysis_id: str, notes: str = "") -> UserHistory:
    h = UserHistory(id=str(uuid.uuid4()), user_id=user_id, analysis_id=analysis_id, notes=notes)
    db.add(h); db.commit(); db.refresh(h); return h

def get_user_analyses(db: Session, user_id: str, limit: int = 20, offset: int = 0):
    return db.query(Analysis)\
             .filter(Analysis.user_id == user_id)\
             .order_by(Analysis.timestamp.desc())\
             .offset(offset).limit(limit).all()

def update_analysis(db: Session, analysis_id: str, updates: dict):
    record = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not record: return None
    for key, val in updates.items():
        if hasattr(record, key):
            setattr(record, key, val)
    db.commit(); db.refresh(record)
    return record
