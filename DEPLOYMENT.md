# Cloud Deployment Guide (GitHub + Render)

This project is pre-configured for **Render** deployment via Blueprint (`render.yaml`) or Docker (`Dockerfile`).

## Services Configured in `render.yaml`
1. **`traffic-ai-api`** (FastAPI Web Service, Free plan)
   - Health check: `/health`
   - Docs (Swagger UI): `/docs`
   - Start command: `uvicorn api.app:app --host 0.0.0.0 --port $PORT`
   - Uses CPU-only PyTorch wheels + `opencv-python-headless` to fit cloud Linux builds.
   - Lazy-loads `yolov8n.pt` only when `/api/detect/frame` is called to keep idle RAM low.
2. **`traffic-ai-dashboard`** (Streamlit Web Service, Free plan)
   - Health check: `/_stcore/health`
   - Start command: `streamlit run four_camera.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false`
3. **`traffic-ai-worker`** (Optional commented Background Worker, Starter plan)
   - Runs `python worker.py` to execute the full 4-camera `main.py` pipeline off the web thread.

## Step 1: Push to GitHub
If pushing to a brand-new or existing empty repository:
```powershell
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
Or open the folder in **GitHub Desktop** → **Publish repository** / **Push origin**.

## Step 2: Deploy on Render
1. Go to https://dashboard.render.com and sign in with **GitHub**.
2. Click **New +** → **Blueprint**.
3. Select your repository (containing `render.yaml`).
4. Click **Apply** — Render will build and launch both `traffic-ai-api` and `traffic-ai-dashboard`.
5. Once live, verify:
   - `https://<your-api-url>/health` → `{"status":"ok", ...}`
   - `https://<your-api-url>/docs` → Interactive FastAPI docs
   - `https://<your-dashboard-url>/` → Smart-City Control Room UI

## Environment Variables
| Variable | Default | Purpose |
| --- | --- | --- |
| `PYTHON_VERSION` | `3.11.11` | Cloud Python runtime |
| `ALLOWED_ORIGINS` | `*` | CORS origins (comma-separated in production) |
| `MODEL_PATH` | `yolov8n.pt` | Path to YOLO model weights |
| `VIDEOS_DIR` | `videos` | Directory containing `cam1.mp4`–`cam4.mp4` |
| `RESULTS_DIR` | `results` | Directory for generated CSVs and PNG graphs |
| `WORKER_INTERVAL_SECONDS` | `0` | `0` = run once, `>0` = repeat interval |
