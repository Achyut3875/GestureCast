# GestureCast Word-Level ISL FastAPI Backend

Serves the trained 262-class Indian Sign Language (ISL) temporal GRU model (`gesturecast_words.keras`) and gloss-to-sentence translation API for the React + TypeScript frontend.

## Model Artifacts (`backend/models/`)
- `gesturecast_words.keras` — Temporal GRU accepting `(None, 30, 159)` and outputting softmax over 262 ISL word classes
- `words_label_encoder.pkl` — Fitted `LabelEncoder`
- `words_config.json` — Sequence length (`30`), feature dimension (`159`), upper-body pose indices (`[0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]`), and class list

## Reports (`backend/reports/`)
- `words_training_curves.png`
- `words_confusion_matrix.png`

## Run Locally

```powershell
cd backend
pip install -r requirements.txt

# Optional: enable Gemini LLM sentence smoothing (offline fallback works automatically if unset)
# $env:GEMINI_API_KEY="your_api_key_here"

uvicorn main:app --reload --port 8000
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns model readiness, sequence shape `(30, 159)`, classes, and Gemini status |
| `POST` | `/predict-word` | Accepts `{ "sequence": [[...159 floats...] x 30] }` → returns `{ "word", "confidence", "top_k" }` |
| `POST` | `/translate-sentence` | Accepts `{ "glosses": ["hello", "i", "sick", "hospital"] }` → returns `{ "sentence", "glosses", "source" }` |
