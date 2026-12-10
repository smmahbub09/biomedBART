"""
model.py — Singleton loader for the BiomedBERT classifier.

The model is loaded once at FastAPI startup and reused across all requests.
This avoids re-downloading from HuggingFace Hub on every request.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

REPO_ID = "smmahbub09/pubmed-biomedbert-classifier"
MAX_LENGTH = 128

LABEL_NAMES = [
    "background",
    "objective",
    "methods",
    "results",
    "conclusions",
]

ID2LABEL = {i: label for i, label in enumerate(LABEL_NAMES)}
LABEL2ID = {label: i for i, label in enumerate(LABEL_NAMES)}

# ──────────────────────────────────────────────────────────────────────────────
# Singleton state
# ──────────────────────────────────────────────────────────────────────────────

_tokenizer = None
_model = None
_device = None


def load_model() -> None:
    """Download and cache the model + tokenizer. Called once at startup."""
    global _tokenizer, _model, _device

    print(f"Loading model from HuggingFace Hub: {REPO_ID}")

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {_device}")

    _tokenizer = AutoTokenizer.from_pretrained(REPO_ID)
    _model = AutoModelForSequenceClassification.from_pretrained(REPO_ID)
    _model = _model.to(_device)
    _model.eval()

    print("Model loaded successfully.")


def get_tokenizer():
    """Return the cached tokenizer (must call load_model first)."""
    if _tokenizer is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _tokenizer


def get_model():
    """Return the cached model (must call load_model first)."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _model


def get_device():
    return _device


# ──────────────────────────────────────────────────────────────────────────────
# Core inference helpers
# ──────────────────────────────────────────────────────────────────────────────

def predict_proba(texts) -> np.ndarray:
    """
    Run inference on a list of strings.
    Returns a (N, 5) numpy array of softmax probabilities.
    """
    tokenizer = get_tokenizer()
    model = get_model()
    device = get_device()

    if isinstance(texts, str):
        texts = [texts]
    elif not isinstance(texts, list):
        texts = list(texts)

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=-1)
    return probs.detach().cpu().numpy()


def predict_single(text: str) -> dict:
    """
    Predict the class of a single sentence.

    Returns:
        {
            "predicted_label": str,
            "label_id": int,
            "confidence": float,
            "probabilities": {label: float, ...}
        }
    """
    probs = predict_proba([text])[0]
    label_id = int(np.argmax(probs))

    return {
        "predicted_label": ID2LABEL[label_id],
        "label_id": label_id,
        "confidence": float(probs[label_id]),
        "probabilities": {
            ID2LABEL[i]: float(p) for i, p in enumerate(probs)
        },
    }
