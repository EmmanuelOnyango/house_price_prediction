import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(REPO_ROOT)))
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import engineer_features  # noqa: E402

MODEL_PATH = PROJECT_DIR / "models" / "best_model.joblib"
META_PATH = PROJECT_DIR / "models" / "best_model_meta.json"


class HouseFeatures(BaseModel):
    """Schema supporting numeric and string representations (e.g., waterfront='N', condition='Average')."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    date: str | int | float | None = Field(default=None)
    bedrooms: Any = None
    bathrooms: Any = None
    sqft_living: Any = None
    sqft_lot: Any = None
    floors: Any = None
    waterfront: str | float | int | None = Field(default=None)
    view: Any = None
    condition: str | float | int | None = Field(default=None)
    grade: Any = None
    sqft_above: Any = None
    sqft_basement: Any = None
    yr_built: Any = None
    yr_renovated: Any = None
    zipcode: str | int | None = Field(default=None)
    lat: Any = None
    long: Any = None
    sqft_living15: Any = None
    sqft_lot15: Any = None


class BatchPredictRequest(BaseModel):
    records: list[HouseFeatures] = Field(..., min_length=1)


state: dict[str, Any] = {
    "model": None,
    "meta": {},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}")

    state["model"] = joblib.load(MODEL_PATH)
    if META_PATH.exists():
        with open(META_PATH) as f:
            state["meta"] = json.load(f)
    else:
        state["meta"] = {}

    yield
    state["model"] = None
    state["meta"] = {}


app = FastAPI(
    title="King County House Price Prediction API",
    version="1.0.0",
    description="Serves the MLflow-selected best regression pipeline for King County house prices.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _predict_from_dicts(rows: list[dict[str, Any]]) -> list[float]:
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    try:
        df_raw = pd.DataFrame(rows)
        df_feat = engineer_features(df_raw)
        preds = model.predict(df_feat)
        return [float(p) for p in preds]
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Prediction failed: {exc}"
        ) from exc


@app.get("/health")
def health() -> dict[str, Any]:
    meta = state.get("meta") or {}
    return {
        "status": "ok",
        "model_loaded": state.get("model") is not None,
        "model_path": str(MODEL_PATH),
        "run_name": meta.get("run_name"),
        "model_class": meta.get("model_class"),
        "metrics": meta.get("metrics"),
    }


@app.post("/predict")
def predict_single(payload: HouseFeatures) -> dict[str, Any]:
    row = payload.model_dump(exclude_none=False)
    pred_price = _predict_from_dicts([row])[0]
    meta = state.get("meta") or {}
    return {
        "predicted_price": round(pred_price, 2),
        "currency": "USD",
        "model_name": meta.get("run_name", "best_model"),
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictRequest) -> dict[str, Any]:
    rows = [item.model_dump(exclude_none=False) for item in request.records]
    preds = _predict_from_dicts(rows)
    meta = state.get("meta") or {}
    return {
        "count": len(preds),
        "currency": "USD",
        "model_name": meta.get("run_name", "best_model"),
        "predictions": [
            {"index": i, "predicted_price": round(val, 2)}
            for i, val in enumerate(preds)
        ],
    }
