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

PROJECT_DIR = Path(
    os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/datasets/house_price_mlops")
)
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import engineer_features  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(PROJECT_DIR / "models" / "best_model.joblib")))
META_PATH = Path(os.environ.get("META_PATH", str(PROJECT_DIR / "models" / "best_model_meta.json")))


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    date: str | int | float | None = Field(default=None)
    bedrooms: float | int | None = Field(default=None, ge=0)
    bathrooms: float | int | None = Field(default=None, ge=0)
    sqft_living: float | int | None = Field(default=None, ge=0)
    sqft_lot: float | int | None = Field(default=None, ge=0)
    floors: float | int | None = Field(default=None, ge=0)
    waterfront: str | float | int | None = Field(default=None)
    view: int | float | None = Field(default=None, ge=0)
    condition: str | float | int | None = Field(default=None)
    grade: int | float | None = Field(default=None, ge=0)
    sqft_above: float | int | None = Field(default=None, ge=0)
    sqft_basement: float | int | None = Field(default=None, ge=0)
    yr_built: int | float | None = Field(default=None)
    yr_renovated: int | float | None = Field(default=None)
    zipcode: str | int | None = Field(default=None)
    lat: float | None = Field(default=None)
    long: float | None = Field(default=None)
    sqft_living15: float | int | None = Field(default=None, ge=0)
    sqft_lot15: float | int | None = Field(default=None, ge=0)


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
        with open(META_PATH, encoding="utf-8") as f:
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

allowed_origins_env = os.environ.get("CORS_ALLOW_ORIGINS", "*")
allow_origins = (
    ["*"]
    if allowed_origins_env.strip() == "*"
    else [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False if allow_origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _predict_from_dicts(rows: list[dict[str, Any]]) -> list[float]:
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    try:
        df_raw = pd.DataFrame(rows).drop(columns=["price"], errors="ignore")
        df_feat = engineer_features(df_raw)
        preds = model.predict(df_feat)
        return [float(p) for p in preds]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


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
