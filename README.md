---
title: GestureCast API
emoji: 🤟
colorFrom: cyan
colorTo: green
sdk: docker
app_port: 7860
---

# GestureCast

**GestureCast** is a real-time, privacy-first Indian Sign Language (ISL) to Voice & Text Translator and Learning Studio.

## Architecture
- **Frontend (React + Vite + Tailwind + MediaPipe):** Runs Hand, Pose, and Face landmark extraction directly in the browser, with a live framing guide, Quick Signs + Custom KNN, Practice Mode, and Two-Way Voice-to-Captions.
- **Backend (FastAPI + TensorFlow/Keras BiGRU):** Serves `POST /predict-word` (30 × 159 `shoulder_v1` holistic sequence inference), `POST /translate-sentence`, `POST /upload-sign-video`, and `POST /retrain-words`.

## Deployment
- **Backend (Hugging Face Spaces — Docker, 16 GB RAM free):** Uses the root `Dockerfile` on port `7860`. Optional secret/env: `ALLOWED_ORIGINS` (defaults to `*`) and `GEMINI_API_KEY`.
- **Frontend (Vercel — Vite):** Set `VITE_API_URL` to your Hugging Face Space URL (`https://<username>-<space-name>.hf.space`).
