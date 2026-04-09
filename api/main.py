"""
Step 8 + 9: FastAPI Application
- POST /predict  → predicted role, confidence, extracted skills
- GET /health    → health check
- POST /predict/batch → batch prediction
- Logging every request to file
"""

import os
import sys
import logging
import time
from datetime import datetime
from typing import List, Optional, Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import get_predictor

# ─── Logging Setup ──────────────────────────────────────────────────────────
LOGS_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "api_requests.log")

# File handler for requests
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

logger = logging.getLogger("micromatch")
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="MicroMatch AI",
    description="Lightweight Resume–Job Matching System. Predicts job roles from resume text.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static Frontend Setup ────────────────────────────────────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ─── Request/Response Schemas ─────────────────────────────────────────────────
class ResumeRequest(BaseModel):
    resume_text: str = Field(
        ...,
        min_length=50,
        description="Raw resume text to analyze",
        example="Experienced Python developer with 5 years in ML and NLP...",
    )


class BatchResumeRequest(BaseModel):
    resumes: Annotated[List[str], Field(min_length=1, max_length=50)] = Field(
        ...,
        description="List of resume texts (max 50)",
    )


class PredictionResponse(BaseModel):
    predicted_role: str
    confidence: float
    top_3_roles: List[List]
    extracted_skills: List[str]
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    timestamp: str


# ─── Middleware: Request Logging ──────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed_ms = round((time.time() - start) * 1000, 2)
    logger.info(
        f"METHOD={request.method} PATH={request.url.path} "
        f"STATUS={response.status_code} LATENCY={elapsed_ms}ms "
        f"CLIENT={request.client.host if request.client else 'unknown'}"
    )
    return response


# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns API status, version, and model availability.
    """
    try:
        predictor = get_predictor()
        predictor._load_artifacts()
        model_ok = True
    except Exception:
        model_ok = False

    return HealthResponse(
        status="healthy" if model_ok else "degraded",
        version="1.0.0",
        model_loaded=model_ok,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: ResumeRequest):
    """
    Predict the most suitable job role from resume text.

    Returns:
    - **predicted_role**: Most likely job category
    - **confidence**: Confidence score (0.0 – 1.0)
    - **top_3_roles**: Top 3 predictions with scores
    - **extracted_skills**: List of detected skills
    - **processing_time_ms**: Inference latency
    """
    t0 = time.time()

    try:
        predictor = get_predictor()
        result = predictor.predict(request.resume_text)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Model not available: {e}")
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal prediction error.")

    elapsed_ms = round((time.time() - t0) * 1000, 2)

    # Log prediction details
    logger.info(
        f"PREDICT | role={result['predicted_role']} confidence={result['confidence']} "
        f"skills={len(result['extracted_skills'])} latency={elapsed_ms}ms "
        f"input_len={len(request.resume_text)}"
    )

    return PredictionResponse(
        predicted_role=result["predicted_role"],
        confidence=result["confidence"],
        top_3_roles=result["top_3_roles"],
        extracted_skills=result["extracted_skills"],
        processing_time_ms=elapsed_ms,
    )


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(request: BatchResumeRequest):
    """
    Predict job roles for multiple resumes at once (max 50).

    Returns list of predictions in the same order as input.
    """
    t0 = time.time()

    results = []
    predictor = get_predictor()

    for i, text in enumerate(request.resumes):
        try:
            r = predictor.predict(text)
            results.append({"index": i, "status": "ok", **r})
        except ValueError as e:
            results.append({"index": i, "status": "error", "detail": str(e)})
        except Exception as e:
            logger.error(f"Batch prediction error at index {i}: {e}")
            results.append({"index": i, "status": "error", "detail": "Processing failed."})

    elapsed_ms = round((time.time() - t0) * 1000, 2)
    logger.info(f"BATCH PREDICT | count={len(request.resumes)} total_latency={elapsed_ms}ms")

    return {"results": results, "count": len(results), "processing_time_ms": elapsed_ms}


@app.get("/", tags=["UI"], include_in_schema=False)
async def serve_frontend():
    """Serve the stunning web frontend."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/info", tags=["Info"])
async def api_info():
    """API root - redirect info."""
    return {
        "name": "MicroMatch AI",
        "description": "Lightweight Resume–Job Matching API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
        "batch_predict": "POST /predict/batch",
    }
