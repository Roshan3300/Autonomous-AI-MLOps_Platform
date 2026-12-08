from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(APP_ROOT.parent / ".env")
load_dotenv(APP_ROOT / ".env")

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from sqlalchemy import text
from starlette.responses import Response

from app.core.database import Base, SessionLocal, engine
from app.api.routes import router

Base.metadata.create_all(bind=engine)

ARTIFACTS = APP_ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

REQUESTS = Counter("mlops_http_requests_total", "HTTP request count", ["method", "path", "status"])
LATENCY = Histogram("mlops_http_request_duration_seconds", "HTTP request latency", ["method", "path"])

app = FastAPI(title="Autonomous AI MLOps Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - started
    route = getattr(request.scope.get("route"), "path", request.url.path)
    REQUESTS.labels(request.method, route, str(response.status_code)).inc()
    LATENCY.labels(request.method, route).observe(elapsed)
    return response

app.include_router(router, prefix="/api")

@app.get("/health")
def health():
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        from fastapi import HTTPException
        raise HTTPException(503, "Database health check failed") from exc
    finally:
        db.close()
    return {"status": "healthy", "groq_configured": bool(os.getenv("GROQ_API_KEY")), "database": "connected"}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
