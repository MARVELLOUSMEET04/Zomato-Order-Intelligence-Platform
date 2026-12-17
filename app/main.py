"""FastAPI serving layer for the Part B models and Part D support assistant."""
from contextlib import asynccontextmanager
import hashlib
import json
import time
import urllib.error
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from chromadb.errors import NotFoundError as ChromaNotFoundError
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.support_assistant import answer as support_answer
from app.partd_common import REFUSAL
from src.features import CATEGORICAL, NUMERIC, build_features
from mlops.monitoring import record

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
WEATHERS = Literal["clear", "rain", "heavy_rain"]
PAYMENTS = Literal["card", "cod", "upi", "wallet"]
CITIES = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: CITIES
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: WEATHERS
    payment_mode: PAYMENTS
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def valid_timestamp(cls, value: str) -> str:
        if not value.strip() or pd.isna(pd.to_datetime(value, errors="coerce")):
            raise ValueError("order_ts must be a valid timestamp")
        return value


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def nonempty_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


def _model_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.eta_pipeline = joblib.load(MODEL_DIR / "eta_pipeline.joblib")
    application.state.cancel_pipeline = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")
    application.state.cancel_threshold = json.loads((MODEL_DIR / "cancel_threshold.json").read_text())["threshold"]
    application.state.eta_version = _model_version(MODEL_DIR / "eta_pipeline.joblib")
    application.state.cancel_version = _model_version(MODEL_DIR / "cancel_pipeline.joblib")
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def prediction_monitor(request: Request, call_next):
    endpoint = request.url.path
    if endpoint not in ("/predict/eta", "/predict/cancel-risk") or request.method != "POST":
        return await call_next(request)
    start = time.perf_counter()
    version = getattr(app.state, "eta_version" if endpoint.endswith("eta") else "cancel_version", None)
    try:
        response = await call_next(request)
    except Exception:
        record(endpoint, version, None, None, (time.perf_counter() - start) * 1000, error=True)
        raise
    record(endpoint, version, getattr(request.state, "prediction", None),
           getattr(request.state, "confidence", None), (time.perf_counter() - start) * 1000,
           error=response.status_code >= 400)
    return response


def _frame(order: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root():
    return {"message": "Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": "lasso", "cancel_risk": "xgboost"},
            "versions": {"eta": app.state.eta_version, "cancel_risk": app.state.cancel_version},
            "feature_lists": {"numeric": NUMERIC, "categorical": CATEGORICAL}}


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    value = float(app.state.eta_pipeline.predict(_frame(order))[0])
    request.state.prediction = value
    return {"eta_minutes": value, "model_version": app.state.eta_version}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest, request: Request):
    probability = float(app.state.cancel_pipeline.predict_proba(_frame(order))[0, 1])
    threshold = float(app.state.cancel_threshold)
    request.state.prediction = probability >= threshold
    request.state.confidence = probability
    return {"cancel_probability": probability, "flag": probability >= threshold,
            "threshold": threshold, "model_version": app.state.cancel_version}


@app.post("/support/ask")
def ask_support(request: SupportRequest):
    try:
        return support_answer(request.question)
    except ChromaNotFoundError as exc:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {"resource": "unavailable", "component": "chromadb_collection",
                                "error_type": type(exc).__name__}}
    except (FileNotFoundError, OSError, TimeoutError, urllib.error.URLError, ModuleNotFoundError) as exc:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {"resource": "unavailable", "error_type": type(exc).__name__}}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Support assistant failed unexpectedly") from exc


app.mount("/journey", StaticFiles(directory=ROOT / "frontend", html=True), name="order-journey")
