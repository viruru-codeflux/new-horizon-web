"""DermAI API — Database ORM Models (SQLAlchemy)."""
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Column, String, Float, Integer, DateTime, Text, Boolean, LargeBinary, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, relationship
import uuid

Base = declarative_base()

def gen_id(): return str(uuid.uuid4())

class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(String, primary_key=True, default=gen_id)
    user_id = Column(String, index=True, nullable=True)
    image_url = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    image_hash = Column(String, index=True)
    top_prediction = Column(String)
    confidence = Column(Float)
    risk_level = Column(String)
    uncertainty_total = Column(Float)
    uncertainty_level = Column(String)
    predictions_json = Column(JSON)
    abcde_json = Column(JSON, nullable=True)
    explanation = Column(Text, nullable=True)
    gradcam_path = Column(String, nullable=True)
    report_path = Column(String, nullable=True)
    processing_time_ms = Column(Float)
    model_version = Column(String)
    body_location = Column(String, nullable=True)
    metadata_json = Column(JSON, nullable=True)

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(String, primary_key=True, default=gen_id)
    analysis_id = Column(String, ForeignKey("analyses.id"), index=True)
    doctor_id = Column(String, index=True)
    correct_diagnosis = Column(String)
    confidence = Column(Float)
    notes = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    used_for_retraining = Column(Boolean, default=False)

class UserHistory(Base):
    __tablename__ = "user_history"
    id = Column(String, primary_key=True, default=gen_id)
    user_id = Column(String, index=True)
    analysis_id = Column(String, ForeignKey("analyses.id"))
    timestamp = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text, nullable=True)
