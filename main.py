from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_model.joblib"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Handwritten Digit Recognizer (MNIST 28×28)",
    description="Recognizes freehand digits 0–9 using an MNIST-trained MLPClassifier (784 normalized pixels, 0.0 to 1.0).",
)

bundle: dict[str, Any] = joblib.load(MODEL_PATH)
model = bundle["model"] if isinstance(bundle, dict) else bundle
scaler = bundle.get("scaler") if isinstance(bundle, dict) else None


class MnistRequest(BaseModel):
    pixels: list[float] = Field(..., min_length=784, max_length=784)


@app.get("/api/info")
def info():
    return {
        "model": type(model).__name__,
        "model_file": MODEL_PATH.name,
        "input_size": 784,
        "grid_size": "28x28",
        "pixel_range": [0.0, 1.0],
        "has_scaler": scaler is not None,
    }


@app.post("/api/predict")
def predict(payload: MnistRequest):
    try:
        clamped = [max(0.0, min(1.0, float(v))) for v in payload.pixels]
        row = np.array([clamped], dtype=float)
        if scaler is not None:
            row = scaler.transform(row)
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0].tolist() if hasattr(model, "predict_proba") else None
        confidence = round(float(max(proba)), 4) if proba else None
        return {
            "prediction": pred,
            "confidence": confidence,
            "probabilities": {str(i): round(float(p), 4) for i, p in enumerate(proba)} if proba else None,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
