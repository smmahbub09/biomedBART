"""
main.py — FastAPI application for BiomedBERT Medical Text Classifier.

Endpoints
---------
GET  /health         Liveness check
POST /predict        Return predicted class + all class probabilities
POST /explain        Return per-token SHAP values for the predicted class
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import shap
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import (
    LABEL_NAMES,
    ID2LABEL,
    load_model,
    predict_proba,
    predict_single,
    get_tokenizer,
)


# ──────────────────────────────────────────────────────────────────────────────
# Lifespan — load model once at startup
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    # nothing to teardown


# ──────────────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="BiomedBERT Medical Text Classifier",
    description=(
        "Classifies PubMed abstract sentences into one of five categories: "
        "background, objective, methods, results, conclusions. "
        "Optionally provides SHAP-based token-level explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the static frontend (opened via file:// or localhost) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Request / Response schemas
# ──────────────────────────────────────────────────────────────────────────────

class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=4096, example="The patients showed significant improvement after 12 weeks of treatment.")


class PredictResponse(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]


class ExplainResponse(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    tokens: list[str]
    shap_values: list[float]          # SHAP values for the predicted class
    shap_min: float
    shap_max: float


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Utility"])
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: TextInput):
    """
    Classify a medical sentence.

    Returns the predicted class, its confidence score, and the probabilities
    for all five classes.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")

    result = predict_single(text)
    return PredictResponse(
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
    )


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
def explain(payload: TextInput):
    """
    Classify a medical sentence AND compute SHAP token attributions.

    SHAP values are returned for the **predicted class** only.
    Positive values (green) push the model toward that class;
    negative values (red) push against it.

    ⚠️  This endpoint can take 5–30 seconds depending on sentence length.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")

    # 1. Predict
    result = predict_single(text)
    predicted_id = result["label_id"]

    # 2. Build SHAP explainer (uses the same predict_proba function from model.py)
    tokenizer = get_tokenizer()
    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(predict_proba, masker, output_names=LABEL_NAMES)

    # 3. Run SHAP
    shap_values = explainer([text])              # shape: (1, n_tokens, 5)
    explanation = shap_values[0, :, predicted_id]  # tokens × predicted class

    tokens: list[str] = list(explanation.data)
    values: list[float] = [float(v) for v in explanation.values]

    # Normalisation bounds for frontend colour scaling
    shap_min = float(min(values))
    shap_max = float(max(values))

    return ExplainResponse(
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        tokens=tokens,
        shap_values=values,
        shap_min=shap_min,
        shap_max=shap_max,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Static frontend — must be mounted LAST so API routes take priority
# ──────────────────────────────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
