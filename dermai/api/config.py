"""DermAI API — Configuration (Pydantic BaseSettings).

All settings are loaded from .env (prefixed DERMAI_) with sensible defaults.


"""
from __future__ import annotations
import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────
    app_name: str = "DermAI"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    database_url: str = Field(default="sqlite:///./dermai.db", validation_alias="DATABASE_URL")

    # ── Supabase ─────────────────────────────────────────
    supabase_url: str = Field(default="", validation_alias="SUPABASE_URL")
    supabase_anon_key: str = Field(default="", validation_alias="SUPABASE_ANON_KEY")
    supabase_service_key: str = Field(default="", validation_alias="SUPABASE_SERVICE_KEY")
    supabase_jwt_secret: str = Field(default="", validation_alias="DERMAI_JWT_SECRET")

    # ── Model ────────────────────────────────────────────
    model_checkpoint: str = Field(default="checkpoints/best_model.pth", validation_alias="MODEL_CHECKPOINT_PATH")
    temperature_path: str = Field(default="checkpoints/temperature.json", validation_alias="TEMPERATURE_PATH")
    model_name: str = "hybrid"
    num_classes: int = 24
    img_size: int = 224
    device: str = Field(default="auto", validation_alias="DERMAI_DEVICE")

    # ── Redis (optional cache) ───────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    cache_ttl: int = 3600

    # ── Storage paths ────────────────────────────────────
    report_dir: str = "outputs/reports"
    upload_dir: str = "outputs/uploads"

    # ── Limits ───────────────────────────────────────────
    max_image_size_mb: int = 10
    rate_limit: str = "30/minute"

    # ── Security ─────────────────────────────────────────
    secret_key: str = Field(default="change-me-in-production", validation_alias="DERMAI_SECRET_KEY")
    jwt_secret: str = Field(default="change-me-in-production", validation_alias="DERMAI_JWT_SECRET")
    frontend_url: str = Field(default="http://localhost:3000", validation_alias="FRONTEND_URL")
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://localhost:8080",
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()
