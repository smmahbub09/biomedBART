```bash
# From the project root
runmed() {
    cd ~/My-Codes/Project-NLP-Medical-Text_Classifier/backend || return
    .venv/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000
}

runmed
# Then visit http://localhost:8000
```

## To expose publicly with ngrok

Open a second terminal and run:

```bash
ngrok http 8000
```

ngrok prints a public URL like `https://abc123.ngrok-free.app` — share that URL.
Both the frontend and API are served through the same tunnel on port 8000.