from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartInput, PredictionOutput

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "heart_model.joblib"

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Serves predictions from a Random Forest trained on the Heart Disease dataset.",
    version="1.0.0",
)

# Load once at startup
try:
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    FEATURES = artifact["features"]
except FileNotFoundError:
    model, FEATURES = None, []


@app.get("/")
def root():
    return {"message": "Heart Disease API. See /docs for Swagger UI."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/info")
def info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type": type(model).__name__,
        "n_estimators": getattr(model, "n_estimators", None),
        "features": FEATURES,
        "target": "heart_disease (true = presence, false = absence)",
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: HeartInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([payload.model_dump()])[FEATURES]
    pred = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])
    return PredictionOutput(heart_disease=bool(pred), probability=round(proba, 4))
