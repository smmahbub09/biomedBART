# BiomedBERT Medical Text Classifier

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![HuggingFace](https://img.shields.io/badge/Model-HuggingFace%20Hub-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/mahbub-09/pubmed-biomedbert-classifier)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-6C63FF?style=flat-square)](https://shap.readthedocs.io/)

An end-to-end NLP web application that classifies sentences from **PubMed Randomized Controlled Trial (RCT)** abstracts into five rhetorical roles—**`background`**, **`objective`**, **`methods`**, **`results`**, and **`conclusions`**—powered by a fine-tuned **BiomedBERT** model with optional **SHAP** token-level explainability.

---

## Features

- **Domain-Specific Classification:** Built on [`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract), fine-tuned on **PubMed RCT 30k** and hosted at [`mahbub-09/pubmed-biomedbert-classifier`](https://huggingface.co/mahbub-09/pubmed-biomedbert-classifier).
- **Interactive Web UI:** Dark-themed single-page interface featuring an animated confidence ring, sorted class probability bars, a built-in example sentence cycler (**Random**), and `Ctrl/Cmd + Enter` shortcut support.
- **SHAP Explainability Layer:** Optional token-level attribution (`Explain with SHAP`) showing which words push the prediction toward (green) or away from (red) the predicted class, plus a table of the top 10 most influential tokens.
- **Single-Origin Serving:** FastAPI serves both the REST API and the static frontend from the same origin, making local development and tunneling (e.g., ngrok) seamless.

---

## Rhetorical Classes

| Label | Description |
| :--- | :--- |
| **`background`** | Background context and motivation for the study |
| **`objective`** | Research objective, aim, or hypothesis |
| **`methods`** | Study design, participants, interventions, and experimental setup |
| **`results`** | Observed outcomes, measurements, and statistical findings |
| **`conclusions`** | Interpretation, clinical implications, and summary takeaways |

---

## Project Structure

```text
Project-NLP-Medical-Text_Classifier/
├── backend/
│   ├── main.py              # FastAPI app (/health, /predict, /explain, static UI)
│   ├── model.py             # Singleton model & tokenizer loader + inference helpers
│   └── requirements.txt     # Pinned Python dependencies
├── frontend/
│   ├── index.html           # Single-page UI layout
│   ├── style.css            # Dark medical theme styling
│   └── app.js               # Vanilla JS API client, confidence ring & SHAP renderer
├── biomedBERT.ipynb         # Model training, evaluation & HuggingFace Hub upload notebook
├── DEPLOY.md                # Cloud deployment guide (Render + Hugging Face Spaces)
├── RUN.md                   # Quick run & ngrok tunneling notes
└── presentation_script.txt  # Project walkthrough / presentation script
```

---

## Quickstart

### Prerequisites
- Python 3.9+
- Internet connection on first startup to download the model weights (~438 MB) from HuggingFace Hub (cached locally afterward).

### 1. Set Up & Start the Backend

```bash
cd backend

# Create and activate a local virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install pinned dependencies
pip install -r requirements.txt

# Start the FastAPI server (serves both API and frontend)
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Open the App

Visit **[http://localhost:8000](http://localhost:8000)** in your browser.

1. Paste a sentence from a PubMed abstract (or click **Random** to cycle through sample sentences).
2. *(Optional)* Toggle **Explain with SHAP** for token-level attributions (~10–30 s on CPU).
3. Click **Classify** (or press **Ctrl/Cmd + Enter**).

> Interactive API docs are also available at **[http://localhost:8000/docs](http://localhost:8000/docs)**.

---

## API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness check (`{"status": "ok"}`) |
| `POST` | `/predict` | Classify a sentence and return label, confidence, and all 5 probabilities |
| `POST` | `/explain` | Classify a sentence and compute per-token SHAP values for the predicted class |

### `POST /predict`

**Request**
```json
{
  "text": "The patients showed significant improvement after 12 weeks of treatment."
}
```

**Response**
```json
{
  "predicted_label": "conclusions",
  "confidence": 0.6437,
  "probabilities": {
    "background": 0.0047,
    "objective": 0.0018,
    "methods": 0.0049,
    "results": 0.3449,
    "conclusions": 0.6437
  }
}
```

### `POST /explain`

Accepts the same JSON body as `/predict` and returns the prediction along with token attributions:

```json
{
  "predicted_label": "results",
  "confidence": 0.912,
  "probabilities": { "...": "..." },
  "tokens": ["The", "patients", "showed", "significant", "..."],
  "shap_values": [0.012, 0.145, 0.082, 0.201, "..."],
  "shap_min": -0.034,
  "shap_max": 0.201
}
```

---

## Deployment

See [DEPLOY.md](DEPLOY.md) for step-by-step instructions on deploying the FastAPI backend to **Render** (Docker) and the static frontend to **Hugging Face Spaces**, or [RUN.md](RUN.md) for quick public sharing with **ngrok**.
