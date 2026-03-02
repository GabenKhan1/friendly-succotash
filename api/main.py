"""
api/main.py  ─  FastAPI async inference service
Author      :  GabenKhan1

Run locally
-----------
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Docker
------
docker build -t ids-api .
docker run -p 8000:8000 ids-api
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")

MODEL_PATH = Path("./models/xgb_ids.json")

# Module-level holder — populated during lifespan startup
_state: dict = {"model": None}


# ── lifespan (replaces deprecated @app.on_event) ───────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; release at shutdown."""
    if MODEL_PATH.exists():
        clf = xgb.XGBClassifier()
        clf.load_model(str(MODEL_PATH))
        _state["model"] = clf
        logger.info("Model loaded from %s", MODEL_PATH)
    else:
        logger.warning(
            "Model file not found at %s — /predict will return 503", MODEL_PATH
        )
    yield
    _state["model"] = None  # cleanup


# ── app ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Network Intrusion Detection API",
    description=(
        "XGBoost binary classifier trained on CIC-IDS-2017 network flow features. "
        "Returns BENIGN / ATTACK label with confidence score."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── schemas ────────────────────────────────────────────────────────────────────
class TrafficSample(BaseModel):
    features: List[float] = Field(
        ...,
        description=(
            "Ordered list of numeric CIC-IDS-2017 flow features "
            "(same column order as training). 77 features expected."
        ),
    )

    model_config = {"json_schema_extra": {"example": {"features": [0.0] * 77}}}


class PredictionResponse(BaseModel):
    label:       str   = Field(..., description="BENIGN or ATTACK")
    probability: float = Field(..., description="Probability of ATTACK class [0, 1]")
    latency_ms:  float = Field(..., description="Server-side inference time (ms)")


class BatchRequest(BaseModel):
    samples: List[TrafficSample]


class BatchResponse(BaseModel):
    predictions:      List[PredictionResponse]
    total_latency_ms: float


# ── helpers ────────────────────────────────────────────────────────────────────
def _get_model() -> xgb.XGBClassifier:
    clf = _state.get("model")
    if clf is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return clf


async def _run_inference(fn, *args):
    """Offload blocking XGBoost predict to a thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, fn, *args)


# ── routes ─────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["ops"])
async def health():
    return {
        "status":       "ok",
        "model_loaded": _state["model"] is not None,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(sample: TrafficSample):
    clf = _get_model()
    X   = np.array(sample.features, dtype=np.float32).reshape(1, -1)

    t0    = time.perf_counter()
    proba = await _run_inference(_predict_proba_single, clf, X)
    lat   = (time.perf_counter() - t0) * 1000

    return PredictionResponse(
        label       = "ATTACK" if proba >= 0.5 else "BENIGN",
        probability = round(float(proba), 4),
        latency_ms  = round(lat, 3),
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
async def predict_batch(request: BatchRequest):
    clf = _get_model()
    X   = np.array([s.features for s in request.samples], dtype=np.float32)

    t0     = time.perf_counter()
    probas = await _run_inference(_predict_proba_batch, clf, X)
    total  = round((time.perf_counter() - t0) * 1000, 3)

    predictions = [
        PredictionResponse(
            label       = "ATTACK" if p >= 0.5 else "BENIGN",
            probability = round(float(p), 4),
            latency_ms  = 0.0,
        )
        for p in probas
    ]
    return BatchResponse(predictions=predictions, total_latency_ms=total)


# ── inference helpers (plain functions, safe to pass to run_in_executor) ───────
def _predict_proba_single(clf: xgb.XGBClassifier, X: np.ndarray) -> float:
    return float(clf.predict_proba(X)[0][1])


def _predict_proba_batch(clf: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    return clf.predict_proba(X)[:, 1]
