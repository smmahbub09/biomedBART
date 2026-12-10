# Deploying BiomedBERT Medical Text Classifier

> **Stack:** FastAPI backend → **Render** · Vanilla HTML/JS frontend → **Hugging Face Spaces**

---

## Architecture Overview

```
Browser
  │
  ├── GET  https://<your-space>.hf.space        ← Static frontend (HF Spaces)
  │         index.html · style.css · app.js
  │
  └── POST https://<your-service>.onrender.com  ← FastAPI backend (Render)
            /predict · /explain · /health
                │
                └── pulls model weights from HuggingFace Hub at startup
                    smmahbub09/pubmed-biomedbert-classifier  (~440 MB)
```

---

## Part 1 — Backend on Render

### Step 1 · Create a `Dockerfile` in `backend/`

Render works best with a `Dockerfile`. Create `backend/Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY main.py model.py ./

# Hugging Face model cache directory
ENV HF_HOME=/app/.cache/huggingface

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

> [!IMPORTANT]
> Set `HF_HOME` so the downloaded model is stored in a predictable path.
> On the free Render plan, the disk is **ephemeral** — the model will be
> re-downloaded on every cold start. This is acceptable for a demo; upgrade
> to a paid plan and add a Render Disk to persist the cache.

---

### Step 2 · Pin your `requirements.txt`

Unversioned dependencies cause silent breakage on redeploy.
Replace `backend/requirements.txt` with pinned versions:

```
fastapi==0.115.5
uvicorn[standard]==0.32.1
transformers==4.47.0
torch==2.5.1
shap==0.46.0
numpy==1.26.4
```

> [!TIP]
> Run `pip freeze` inside your local `.venv` to get the exact versions that
> already work together on your machine.

---

### Step 3 · Update CORS in `main.py`

The current config allows `*` (all origins), which is fine for now. Once you
know your HF Spaces URL, **tighten it** to avoid abuse:

```python
# main.py — replace the existing add_middleware block
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://<your-hf-username>-<your-space-name>.hf.space",
        "http://localhost:3000",   # keep for local dev
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)
```

---

### Step 4 · Push backend to GitHub

Render deploys from a Git repository. Your repo layout should look like:

```
Project-NLP-Medical-Text-Classifier/
├── backend/
│   ├── Dockerfile          ← new
│   ├── main.py
│   ├── model.py
│   └── requirements.txt    ← pinned
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── ...
```

Push everything to GitHub (or GitLab / Bitbucket).

---

### Step 5 · Create a Render Web Service

1. Go to [render.com](https://render.com) → **New → Web Service**
2. Connect your GitHub repo
3. Fill in the settings:

| Setting | Value |
|---|---|
| **Root Directory** | `backend` |
| **Runtime** | `Docker` |
| **Instance Type** | `Free` (or `Starter` for no cold-start) |
| **Region** | Choose closest to your users |

4. Click **Create Web Service** and wait for the first deploy  
   *(the initial build + model download takes ~5–10 minutes)*

5. Copy your service URL — it looks like:  
   `https://biomedbert-backend.onrender.com`

---

### Step 6 · Test the backend

```bash
# Health check
curl https://biomedbert-backend.onrender.com/health

# Predict
curl -X POST https://biomedbert-backend.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Patients showed significant improvement after 12 weeks."}'
```

You should receive JSON with `predicted_label`, `confidence`, and `probabilities`.

> [!WARNING]
> **Cold-start delay:** On Render's free tier, the service sleeps after
> 15 minutes of inactivity. The next request wakes it up but takes
> **60–120 seconds** (plus model re-download on first wake). Consider adding
> a visible "warming up…" message to your frontend, or upgrade to a paid plan.

---

## Part 2 — Frontend on Hugging Face Spaces

HF Spaces can serve a **static HTML site** using the built-in `Static` SDK — no server needed.

### Step 1 · Create a new Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose settings:

| Setting | Value |
|---|---|
| **Space SDK** | `Static` |
| **Space name** | e.g. `biomedbert-classifier` |
| **Visibility** | Public |

3. Click **Create Space**

---

### Step 2 · Update the API URL in `app.js`

Change line 13 of `frontend/app.js` from the localhost URL to your Render URL:

```js
// Before
const API_BASE = 'http://localhost:8000';

// After
const API_BASE = 'https://biomedbert-backend.onrender.com';
```

---

### Step 3 · Push frontend files to the Space

HF Spaces uses a Git repository. Clone it and copy your files in:

```bash
# Clone the Space repo (replace with your username/space-name)
git clone https://huggingface.co/spaces/<your-username>/biomedbert-classifier
cd biomedbert-classifier

# Copy frontend files
cp /path/to/Project-NLP-Medical-Text-Classifier/frontend/index.html .
cp /path/to/Project-NLP-Medical-Text-Classifier/frontend/style.css  .
cp /path/to/Project-NLP-Medical-Text-Classifier/frontend/app.js     .

# Commit and push
git add .
git commit -m "Deploy BiomedBERT classifier frontend"
git push
```

> [!NOTE]
> HF Spaces requires Git LFS for files > 10 MB. Your three frontend files are
> tiny (< 20 KB total), so **no LFS setup is needed**.

Your Space will be live at:  
`https://huggingface.co/spaces/<your-username>/biomedbert-classifier`

---

## Part 3 — Wiring It Together

After both deployments:

| Component | URL |
|---|---|
| **Frontend** | `https://huggingface.co/spaces/<user>/biomedbert-classifier` |
| **Backend** | `https://<service>.onrender.com` |
| **Auto API Docs** | `https://<service>.onrender.com/docs` |

Verify end-to-end:
1. Open the HF Spaces URL in your browser
2. Paste a PubMed sentence and click **Classify**
3. Toggle **Explain with SHAP** and re-classify (expect 10–30 s)

---

## Summary of Files to Create / Modify

| File | Action | Why |
|---|---|---|
| `backend/Dockerfile` | **Create** | Render Docker deployment |
| `backend/requirements.txt` | **Update** | Pin versions for reproducibility |
| `backend/main.py` | **Update** | Tighten CORS origins after getting HF URL |
| `frontend/app.js` line 13 | **Update** | Point `API_BASE` to your Render service URL |

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `CORS error` in browser console | `allow_origins` mismatch | Add your exact HF Spaces URL to `allow_origins` in `main.py` |
| `502 Bad Gateway` from Render | Service starting up or OOM | Wait 2 min; check Render logs; upgrade RAM if OOM |
| Model download fails on Render | Wrong env or no network | Model downloads at **runtime** not build time — check Render runtime logs |
| SHAP endpoint times out | Render free tier 30 s HTTP timeout | Upgrade to paid plan or add a warning in UI |
| HF Space shows blank page | `app.js` still points to `localhost` | Double-check line 13 of `app.js` is updated |
| `/explain` returns 500 | SHAP + transformers version conflict | Pin `shap==0.46.0` and `transformers==4.47.0` together |

---

## Optional Enhancements

- **Custom domain on Render** — Add a custom domain in *Render Dashboard → Settings → Custom Domains*.
- **Render health check** — Set the health-check path to `/health` in the Render dashboard for accurate uptime monitoring.
- **Model caching with Render Disk** — Mount a Render Disk at `/app/.cache/huggingface` (paid feature) so the model is only downloaded once across restarts.
- **Rate limiting** — Add `slowapi` to the FastAPI backend to prevent abuse of the `/explain` endpoint.
- **Gradio alternative** — If you want a single-service deployment with zero frontend work, rewrite the UI as a [Gradio app](https://www.gradio.app/) and host it in a `Gradio` HF Space. You lose the custom dark UI but gain simplicity.
