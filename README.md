# GestureCast

**GestureCast** is a real-time, privacy-first Indian Sign Language (ISL) to Voice & Text Translator and Learning Studio.

## Architecture
- **Frontend (React + Vite + Tailwind + MediaPipe):** Runs Hand, Pose, and Face landmark extraction directly in the browser, with a live framing guide, Quick Signs + Custom KNN, Practice Mode, and Two-Way Voice-to-Captions.
- **Backend (FastAPI + ONNX Runtime BiGRU):** Serves `POST /predict-word` (30 × 159 `shoulder_v1` holistic sequence inference via lightweight `onnxruntime`), `POST /translate-sentence`, and `POST /upload-sign-video`.

## Free-Tier Cloud Deployment
- **Backend (Render Free — Singapore, 512 MB RAM):**
  - Runtime: **Docker**, Root Directory: *(repo root)*, Dockerfile Path: `backend/Dockerfile`
  - Env var: `ALLOWED_ORIGINS` (comma-separated Vercel URLs, or `*` default)
  - Uses `backend/models/gesturecast_words.onnx` (`1.37 MB`) via `onnxruntime` to stay well under Render Free's 512 MB RAM limit.
- **Frontend (Vercel — Vite):**
  - Import repo with Vite preset (`vercel.json` handles SPA routing)
  - Env var: `VITE_API_URL` = your Render service URL
