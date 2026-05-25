"""
DermAI — FastAPI Application
Production-ready backend serving all model capabilities.

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations
import logging, time, uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.config import settings
from api.database.session import init_db
from api.models.responses import HealthResponse, ErrorResponse

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("dermai.api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB, load model, warm up."""
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    init_db()
    try:
        from api.dependencies import get_model_loader
        loader = get_model_loader()
        logger.info(f"Model health: {loader.health_check()}")
    except Exception as e:
        logger.warning(f"Model not loaded (OK for dev): {e}")
    yield
    logger.info("Shutting down")

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered skin disease analysis API",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS
ALLOWED_ORIGINS = list(set([
    settings.frontend_url,
    "http://localhost:3000",
    "http://127.0.0.1:3000",
] + settings.cors_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,          # ← CRITICAL: must be True for httpOnly cookie
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    logger.info(f"[{req_id}] {request.method} {request.url.path}")
    try:
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"[{req_id}] {response.status_code} ({elapsed:.0f}ms)")
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Processing-Time-Ms"] = f"{elapsed:.1f}"
        return response
    except Exception as e:
        logger.error(f"[{req_id}] Error: {e}")
        return JSONResponse(status_code=500, content={"error": "Internal server error", "detail": str(e), "status_code": 500})

# Global error handler
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail, "detail": str(exc.detail), "status_code": exc.status_code})

# Health check
@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    model_ok = False
    try:
        from api.dependencies import get_model_loader
        model_ok = get_model_loader().health_check()
    except Exception: pass
    cache_ok = False
    try:
        from api.dependencies import get_cache
        cache_ok = get_cache().connected
    except Exception: pass
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except Exception: pass
    return HealthResponse(status="healthy", model_loaded=model_ok, version=settings.app_version,
                          gpu_available=gpu_available, cache_connected=cache_ok)

# Metrics (basic)
@app.get("/metrics", tags=["system"])
async def metrics():
    try:
        from api.dependencies import get_cache
        return {"cache": get_cache().stats()}
    except Exception: return {"cache": {}}

# Register routers
from api.routers import analysis, tracking, reports, feedback, auth, appointments, admin, doctor
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(doctor.router)
app.include_router(analysis.router)
app.include_router(tracking.router)
app.include_router(reports.router)
app.include_router(feedback.router)
app.include_router(appointments.router)

@app.get("/", tags=["system"])
async def root():
    return {"name": settings.app_name, "version": settings.app_version,
            "docs": "/docs", "health": "/health"}
