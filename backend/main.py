"""
GestureCast Word-Level ISL FastAPI Backend.

Loads the 262-class ISL temporal GRU model (`gesturecast_words.keras`),
`words_label_encoder.pkl`, and `words_config.json` at startup, and exposes:
  - GET  /health
  - POST /predict-word        (30 x 159 holistic landmark sequence -> word + top_k)
  - POST /translate-sentence  (ISL gloss sequence -> natural English via Gemini or offline fallback)
"""

from __future__ import annotations

import gc
import json
import math
import os
import pickle
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from train_local import (
    RECORDED_DIR,
    apply_shoulder_normalization as shared_shoulder_norm,
    sanitize_word_name,
    train_local_word_model,
)
from video_extractor import SUPPORTED_VIDEO_EXTENSIONS, extract_video_sequence

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

ONNX_MODEL_PATH = MODELS_DIR / "gesturecast_words.onnx"
MODEL_PATH = MODELS_DIR / "gesturecast_words.keras"
ENCODER_PATH = MODELS_DIR / "words_label_encoder.pkl"
CONFIG_PATH = MODELS_DIR / "words_config.json"
DEBUG_LOG_PATH = BASE_DIR / "debug_log.json"
DEBUG_LOG_MAX_ENTRIES = 20
MAX_UPLOAD_VIDEO_BYTES = 25 * 1024 * 1024  # 25 MB safety cap per video file

DEFAULT_SEQ_LEN = 30
DEFAULT_NUM_FEATURES = 159
DEFAULT_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

GEMINI_SYSTEM_PROMPT = (
    "Convert this sequence of Indian Sign Language (ISL) word glosses into a "
    "single natural, grammatically correct English sentence. Output only the sentence."
)

# Clean display/grammar normalization for merged INCLUDE ISL gloss tokens
GLOSS_NORMALIZATION_MAP: dict[str, str] = {
    "goodmorning": "good morning",
    "goodafternoon": "good afternoon",
    "goodevening": "good evening",
    "goodnight": "good night",
    "howareyou": "how are you",
    "thankyou": "thank you",
    "biglarge": "big",
    "smalllittle": "small",
    "storeorshop": "store",
    "streetorroad": "street",
    "trainstation": "train station",
    "trainticket": "train ticket",
    "tshirt": "T-shirt",
    "youplural": "you all",
    "exmonsoon": "monsoon",
    "raceethnicity": "ethnicity",
    "cellphone": "cell phone",
}

GREETING_GLOSSES = {
    "hello",
    "hi",
    "good morning",
    "good afternoon",
    "good evening",
    "good night",
    "namaste",
}

QUESTION_PHRASES = {"how are you"}
QUESTION_STARTERS = {"what", "where", "when", "who", "why", "how"}

STATE_ADJECTIVES = {
    "alive",
    "alright",
    "bad",
    "beautiful",
    "big",
    "blind",
    "clean",
    "cold",
    "cool",
    "deaf",
    "dirty",
    "dry",
    "famous",
    "fast",
    "good",
    "happy",
    "hard",
    "healthy",
    "heavy",
    "hot",
    "hungry",
    "loud",
    "new",
    "nice",
    "old",
    "pleased",
    "poor",
    "quiet",
    "rich",
    "sad",
    "sick",
    "slow",
    "small",
    "sorry",
    "strong",
    "tall",
    "thirsty",
    "tired",
    "ugly",
    "warm",
    "weak",
    "wet",
    "young",
}

PLACE_NOUNS = {
    "bank",
    "bathroom",
    "bedroom",
    "city",
    "court",
    "home",
    "hospital",
    "house",
    "kitchen",
    "library",
    "market",
    "office",
    "park",
    "restaurant",
    "school",
    "store",
    "street",
    "temple",
    "train station",
    "university",
}

ROLE_NOUNS = {
    "actor",
    "adult",
    "artist",
    "author",
    "boy",
    "brother",
    "child",
    "daughter",
    "doctor",
    "father",
    "friend",
    "girl",
    "grandfather",
    "grandmother",
    "husband",
    "king",
    "lawyer",
    "man",
    "manager",
    "mother",
    "neighbour",
    "parent",
    "patient",
    "player",
    "police",
    "president",
    "priest",
    "queen",
    "reporter",
    "secretary",
    "sister",
    "soldier",
    "son",
    "student",
    "teacher",
    "waiter",
    "wife",
    "woman",
}

NEED_ITEMS = {
    "medicine",
    "water",
    "help",
    "money",
    "food",
    "doctor",
    "police",
    "key",
    "phone",
    "cell phone",
    "telephone",
    "train ticket",
    "bill",
}


class WordModelState:
    def __init__(self) -> None:
        self.model: Any = None
        self.onnx_session: Any = None
        self.onnx_input_name: str = "input_sequence"
        self.onnx_output_name: str = "probabilities"
        self.runtime: str = "none"
        self.label_encoder: Any = None
        self.config: dict[str, Any] = {}
        self.seq_len: int = DEFAULT_SEQ_LEN
        self.num_features: int = DEFAULT_NUM_FEATURES
        self.pose_indices: list[int] = list(DEFAULT_POSE_INDICES)
        self.classes: list[str] = []
        self.val_accuracy: float | None = None
        self.normalization: str = "none"
        self.model_loaded: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        if not CONFIG_PATH.exists():
            self.model_loaded = False
            self.load_error = "Missing words_config.json in backend/models/."
            print(f"[GestureCast API] WARNING: {self.load_error}")
            return

        if not ONNX_MODEL_PATH.exists() and not MODEL_PATH.exists():
            self.model_loaded = False
            self.load_error = (
                "Missing model file (gesturecast_words.onnx or gesturecast_words.keras) in backend/models/."
            )
            print(f"[GestureCast API] WARNING: {self.load_error}")
            return

        try:
            self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            self.seq_len = int(self.config.get("seq_len", DEFAULT_SEQ_LEN))
            self.num_features = int(
                self.config.get("num_features", DEFAULT_NUM_FEATURES)
            )
            self.pose_indices = [
                int(i) for i in self.config.get("pose_indices", DEFAULT_POSE_INDICES)
            ]
            self.val_accuracy = self.config.get("val_accuracy")
            self.normalization = str(self.config.get("normalization", "none"))
            config_classes = [str(c) for c in self.config.get("classes", [])]

            # Prefer classes directly from words_config.json (zero sklearn/joblib RAM overhead).
            # Only load words_label_encoder.pkl as a fallback when config_classes is absent.
            self.label_encoder = None
            if config_classes:
                self.classes = config_classes
            elif ENCODER_PATH.exists():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        import joblib

                        self.label_encoder = joblib.load(ENCODER_PATH)
                        self.classes = [str(c) for c in self.label_encoder.classes_]
                    except Exception:
                        try:
                            with ENCODER_PATH.open("rb") as f:
                                self.label_encoder = pickle.load(f)
                            self.classes = [str(c) for c in self.label_encoder.classes_]
                        except Exception:
                            self.label_encoder = None
                            self.classes = []

            self.model = None
            self.onnx_session = None
            self.runtime = "none"

            # Prefer lightweight ONNX Runtime (uses ~60-90 MB RAM vs ~500 MB for TensorFlow)
            if ONNX_MODEL_PATH.exists():
                try:
                    import onnxruntime as ort

                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = 1
                    sess_opts.inter_op_num_threads = 1
                    sess_opts.enable_mem_pattern = False
                    sess_opts.enable_cpu_mem_arena = False

                    self.onnx_session = ort.InferenceSession(
                        str(ONNX_MODEL_PATH),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self.onnx_input_name = self.onnx_session.get_inputs()[0].name
                    self.onnx_output_name = self.onnx_session.get_outputs()[0].name
                    self.runtime = "onnxruntime"

                    dummy = np.zeros(
                        (1, self.seq_len, self.num_features), dtype=np.float32
                    )
                    _ = self.onnx_session.run(
                        [self.onnx_output_name], {self.onnx_input_name: dummy}
                    )
                except Exception as onnx_exc:
                    print(
                        f"[GestureCast API] WARNING: ONNX load failed ({onnx_exc}); falling back to Keras."
                    )
                    self.onnx_session = None

            if self.onnx_session is None:
                if not MODEL_PATH.exists():
                    raise RuntimeError(
                        "ONNX Runtime failed to load and gesturecast_words.keras is missing."
                    )
                import tensorflow as tf

                self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                self.runtime = "tensorflow"
                dummy = np.zeros((1, self.seq_len, self.num_features), dtype=np.float32)
                _ = self.model(dummy, training=False)

            self.model_loaded = True
            self.load_error = None
            gc.collect()
            print(
                f"[GestureCast API] Loaded word model ({self.runtime}): "
                f"shape=(None, {self.seq_len}, {self.num_features}), "
                f"classes={len(self.classes)}, normalization={self.normalization}."
            )
        except Exception as exc:  # pragma: no cover
            self.model_loaded = False
            self.load_error = f"Failed to load word model: {exc}"
            print(f"[GestureCast API] ERROR: {self.load_error}")

    def decode_index(self, idx: int) -> str:
        if self.label_encoder is not None:
            try:
                return str(self.label_encoder.inverse_transform([idx])[0])
            except Exception:
                pass
        if 0 <= idx < len(self.classes):
            return self.classes[idx]
        return f"class_{idx}"

    @staticmethod
    def apply_shoulder_normalization(seq: np.ndarray) -> np.ndarray:
        return shared_shoulder_norm(seq)

    def prepare_sequence(
        self, raw_sequence: list[list[float | None]]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Converts incoming [T][F] sequence into a clean (1, seq_len, num_features) float32 tensor,
        replacing any None/NaN/Inf values with 0.0 and collecting diagnostic metrics.
        """
        arr = np.zeros((self.seq_len, self.num_features), dtype=np.float32)
        frames = raw_sequence[-self.seq_len :]
        start_row = self.seq_len - len(frames)

        nan_count = 0
        raw_cols = len(raw_sequence[0]) if raw_sequence and isinstance(raw_sequence[0], list) else 0

        for r_idx, frame in enumerate(frames):
            if not isinstance(frame, list):
                nan_count += self.num_features
                continue
            limit = min(len(frame), self.num_features)
            for c_idx in range(limit):
                val = frame[c_idx]
                if val is None:
                    nan_count += 1
                    continue
                try:
                    fval = float(val)
                    if math.isfinite(fval):
                        arr[start_row + r_idx, c_idx] = fval
                    else:
                        nan_count += 1
                except (TypeError, ValueError):
                    nan_count += 1

        non_zero_frames = int(np.sum(np.any(np.abs(arr) > 1e-6, axis=1)))
        lh_abs_sum = float(np.sum(np.abs(arr[:, 0:63])))
        rh_abs_sum = float(np.sum(np.abs(arr[:, 63:126])))
        pose_abs_sum = float(np.sum(np.abs(arr[:, 126:159])))

        # Alignment diagnostics: compare hand wrist X vs anatomical Pose left(15)/right(16) wrist X
        # pose_indices = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] -> 15 is slot 5 (126+15=141), 16 is slot 6 (126+18=144)
        lh_wrist_x_vals = arr[:, 0][np.abs(arr[:, 0]) > 1e-6]
        rh_wrist_x_vals = arr[:, 63][np.abs(arr[:, 63]) > 1e-6]
        pose_lw_x_vals = arr[:, 141][np.abs(arr[:, 141]) > 1e-6]
        pose_rw_x_vals = arr[:, 144][np.abs(arr[:, 144]) > 1e-6]

        diag = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_shape": [len(raw_sequence), raw_cols],
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "non_zero_frames": non_zero_frames,
            "min_val": round(float(np.min(arr)), 6),
            "max_val": round(float(np.max(arr)), 6),
            "lh_abs_sum": round(lh_abs_sum, 4),
            "rh_abs_sum": round(rh_abs_sum, 4),
            "pose_abs_sum": round(pose_abs_sum, 4),
            "lh_wrist_x": round(float(lh_wrist_x_vals.mean()), 4) if lh_wrist_x_vals.size else None,
            "pose_lw_x": round(float(pose_lw_x_vals.mean()), 4) if pose_lw_x_vals.size else None,
            "rh_wrist_x": round(float(rh_wrist_x_vals.mean()), 4) if rh_wrist_x_vals.size else None,
            "pose_rw_x": round(float(pose_rw_x_vals.mean()), 4) if pose_rw_x_vals.size else None,
            "nan_count": int(nan_count),
        }

        if self.normalization == "shoulder_v1":
            arr = self.apply_shoulder_normalization(arr)

        return np.expand_dims(arr, axis=0), diag

    def _append_debug_log(self, entry: dict[str, Any]) -> None:
        try:
            existing: list[dict[str, Any]] = []
            if DEBUG_LOG_PATH.exists():
                raw = json.loads(DEBUG_LOG_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    existing = raw
            existing.append(entry)
            existing = existing[-DEBUG_LOG_MAX_ENTRIES:]
            DEBUG_LOG_PATH.write_text(
                json.dumps(existing, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[GestureCast API] Failed to write debug_log.json: {exc}")

    def predict_word(self, sequence: list[list[float | None]], top_k: int = 3) -> dict[str, Any]:
        if not self.model_loaded or (self.onnx_session is None and self.model is None):
            raise RuntimeError(self.load_error or "Word GRU model is not loaded.")

        x, diag = self.prepare_sequence(sequence)
        if self.onnx_session is not None:
            raw_probs = self.onnx_session.run(
                [self.onnx_output_name], {self.onnx_input_name: x}
            )[0][0]
            probs = np.asarray(raw_probs, dtype=np.float32)
        else:
            probs_tensor = self.model(x, training=False)
            probs = np.asarray(probs_tensor.numpy()[0], dtype=np.float32)
        probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)

        k = min(top_k, len(probs))
        top_indices = np.argsort(probs)[::-1][:k]
        top_list = [
            {
                "word": self.decode_index(int(idx)),
                "confidence": round(float(probs[int(idx)]), 4),
            }
            for idx in top_indices
        ]

        diag["top_3"] = top_list
        self._append_debug_log(diag)

        best = top_list[0]
        return {
            "word": best["word"],
            "confidence": best["confidence"],
            "top_k": top_list,
        }


def _clean_gloss(token: str) -> str:
    t = token.strip().lower()
    if not t:
        return ""
    return GLOSS_NORMALIZATION_MAP.get(t, t)


def _article_for(noun: str) -> str:
    return "an" if noun[:1].lower() in {"a", "e", "i", "o", "u"} else "a"


def translate_glosses_offline(raw_glosses: list[str]) -> str:
    """
    Deterministic, zero-latency offline ISL gloss-to-English sentence builder.
    Handles greetings, pronouns, adjectives, places, needs, and general phrases cleanly.
    """
    tokens = [_clean_gloss(g) for g in raw_glosses if g and g.strip()]
    if not tokens:
        return ""

    # Deduplicate accidental consecutive duplicates
    deduped: list[str] = []
    for tok in tokens:
        if not deduped or deduped[-1] != tok:
            deduped.append(tok)

    prefix_parts: list[str] = []
    rest = list(deduped)

    # Pull leading greetings or "thank you"
    while rest and rest[0] in GREETING_GLOSSES:
        prefix_parts.append(rest.pop(0))

    if not rest:
        greeting = ", ".join(prefix_parts)
        return greeting[:1].upper() + greeting[1:] + "."

    # Single-phrase direct question like "how are you"
    if rest == ["how are you"]:
        body = "how are you"
        if prefix_parts:
            sentence = f"{', '.join(prefix_parts)}, {body}"
        else:
            sentence = body
        return sentence[:1].upper() + sentence[1:] + "?"

    # Build natural clause for common ISL gloss structures (e.g. ["i", "sick", "hospital"])
    clauses: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        nxt = rest[i + 1] if i + 1 < len(rest) else None

        # Pronoun + state/role/place/need
        if tok in {"i", "he", "she", "we", "they", "you", "you all", "it"}:
            pron = "I" if tok == "i" else tok
            be_verb = (
                "am"
                if tok == "i"
                else "is"
                if tok in {"he", "she", "it"}
                else "are"
            )
            need_verb = "needs" if tok in {"he", "she", "it"} else "need"
            go_verb = "going"

            if nxt in STATE_ADJECTIVES:
                clauses.append(f"{pron} {be_verb} {nxt}")
                i += 2
                continue
            if nxt in ROLE_NOUNS:
                if tok in {"we", "they", "you all"}:
                    clauses.append(f"{pron} {be_verb} {nxt}s")
                else:
                    clauses.append(f"{pron} {be_verb} {_article_for(nxt)} {nxt}")
                i += 2
                continue
            if nxt in NEED_ITEMS:
                clauses.append(f"{pron} {need_verb} {nxt}")
                i += 2
                continue
            if nxt in PLACE_NOUNS:
                dest = "home" if nxt == "home" else f"to the {nxt}"
                clauses.append(f"{pron} {be_verb} {go_verb} {dest}")
                i += 2
                continue

            clauses.append(pron)
            i += 1
            continue

        # Trailing place after an established state/subject (e.g., "I am sick" + "hospital")
        if tok in PLACE_NOUNS and clauses:
            dest = "home" if tok == "home" else f"to the {tok}"
            if any(w in clauses[-1].lower() for w in ("sick", "bad", "weak", "cold", "hot")):
                clauses.append(f"need to go {dest}")
            else:
                clauses.append(f"at the {tok}" if tok != "home" else "at home")
            i += 1
            continue

        # Standalone need item following a state/greeting (e.g., "I am sick" + "medicine")
        if tok in NEED_ITEMS:
            if clauses and any(w in clauses[-1].lower() for w in ("i am", "i need", "sick")):
                clauses.append(f"need {tok}")
            elif not clauses:
                clauses.append(f"I need {tok}")
            else:
                clauses.append(tok)
            i += 1
            continue

        # Standalone place when no subject given (e.g., ["hospital"])
        if tok in PLACE_NOUNS and not clauses and len(rest) == 1:
            clauses.append(f"I need to go to the {tok}" if tok != "home" else "I want to go home")
            i += 1
            continue

        clauses.append("I" if tok == "i" else tok)
        i += 1

    # Join clauses cleanly
    if len(clauses) == 1:
        body = clauses[0]
    elif len(clauses) == 2 and (
        clauses[1].startswith("need ")
        or clauses[1].startswith("at ")
        or clauses[1].startswith("I ")
    ):
        joiner = " " if clauses[1].startswith("at ") else " and "
        body = f"{clauses[0]}{joiner}{clauses[1]}"
    else:
        body = " ".join(clauses)

    if prefix_parts:
        prefix = ", ".join(prefix_parts)
        sentence = f"{prefix}, {body}"
    else:
        sentence = body

    sentence = " ".join(sentence.split()).strip()
    if not sentence:
        return ""

    sentence = sentence[0].upper() + sentence[1:]

    # Ensure terminal punctuation
    first_body_word = rest[0].split()[0] if rest else ""
    is_question = (
        first_body_word in QUESTION_STARTERS
        or any(q in sentence.lower() for q in QUESTION_PHRASES)
    )
    if sentence[-1] not in ".!?":
        sentence += "?" if is_question else "."

    return sentence


def translate_glosses_with_gemini(
    glosses: list[str], language: str = "en"
) -> str | None:
    """Calls Gemini REST API if GEMINI_API_KEY is set; returns None on any failure."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    clean = [_clean_gloss(g) for g in glosses if g and g.strip()]
    if not clean:
        return None

    target_lang_map = {
        "en": "English",
        "hi": "Hindi (in Devanagari script)",
        "or": "Odia (in Odia script)",
    }
    target_lang = target_lang_map.get(language.lower(), "English")
    prompt_text = (
        f"Convert this sequence of Indian Sign Language (ISL) word glosses into a "
        f"single natural, grammatically correct {target_lang} sentence. Output only the sentence."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            f"{prompt_text}\n\n"
                            f"ISL glosses: {', '.join(clean)}"
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 64,
        },
    }

    body_bytes = json.dumps(payload).encode("utf-8")
    for model_name in ("gemini-2.0-flash", "gemini-2.5-flash"):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            if not candidates:
                continue
            parts = candidates[0].get("content", {}).get("parts") or []
            text = " ".join(str(p.get("text", "")).strip() for p in parts).strip()
            text = text.strip("\"' \n\r")
            if text:
                return text
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            continue

    return None


state = WordModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="GestureCast ISL Word-Level ML Backend",
    version="2.0.0",
    description="FastAPI server for 262-class ISL word GRU inference and gloss-to-sentence translation.",
    lifespan=lifespan,
)

_raw_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
if not _raw_allowed_origins or _raw_allowed_origins == "*":
    _cors_allow_origins = ["*"]
    _cors_allow_credentials = False
else:
    _cors_allow_origins = [
        origin.strip().rstrip("/")
        for origin in _raw_allowed_origins.split(",")
        if origin.strip()
    ]
    if not _cors_allow_origins or "*" in _cors_allow_origins:
        _cors_allow_origins = ["*"]
        _cors_allow_credentials = False
    else:
        _cors_allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allow_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictWordRequest(BaseModel):
    sequence: list[list[float | None]] = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Rolling sequence of holistic frames with shape [30][159].",
    )


class TopKPrediction(BaseModel):
    word: str
    confidence: float


class PredictWordResponse(BaseModel):
    word: str
    confidence: float
    top_k: list[TopKPrediction]


class TranslateSentenceRequest(BaseModel):
    glosses: list[str] = Field(
        ...,
        description="Ordered list of recognized ISL word glosses.",
    )
    language: str = Field(
        default="en",
        description="Target output language code: en, hi, or or.",
    )


class TranslateSentenceResponse(BaseModel):
    sentence: str
    glosses: list[str]
    source: str


class RecordSampleRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=40)
    sequence: list[list[float | None]] = Field(..., min_length=1, max_length=120)


def _get_recorded_word_counts() -> dict[str, int]:
    if not RECORDED_DIR.exists():
        return {}
    counts: dict[str, int] = {}
    for d in sorted(RECORDED_DIR.iterdir()):
        if d.is_dir():
            n = len(list(d.glob("*.npy")))
            if n > 0:
                counts[d.name] = n
    return counts


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "GestureCast ISL Word-Level API",
        "status": "ok",
        "runtime": state.runtime,
        "model_loaded": state.model_loaded,
        "num_classes": len(state.classes),
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "runtime": state.runtime,
        "model_loaded": state.model_loaded,
        "seq_len": state.seq_len,
        "num_features": state.num_features,
        "pose_indices": state.pose_indices,
        "num_classes": len(state.classes),
        "val_accuracy": state.val_accuracy,
        "classes": state.classes,
        "gemini_enabled": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "message": (
            f"Word BiGRU ready via {state.runtime} ({len(state.classes)} ISL classes)"
            if state.model_loaded
            else state.load_error or "Word model not loaded"
        ),
    }


@app.post("/predict-word", response_model=PredictWordResponse)
def predict_word(req: PredictWordRequest) -> PredictWordResponse:
    if not state.model_loaded:
        raise HTTPException(
            status_code=503,
            detail=state.load_error or "Word GRU model is not loaded.",
        )

    try:
        result = state.predict_word(req.sequence, top_k=3)
        return PredictWordResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.post("/translate-sentence", response_model=TranslateSentenceResponse)
def translate_sentence(req: TranslateSentenceRequest) -> TranslateSentenceResponse:
    clean_glosses = [g.strip() for g in req.glosses if g and g.strip()]
    if not clean_glosses:
        return TranslateSentenceResponse(sentence="", glosses=[], source="fallback")

    llm_sentence = translate_glosses_with_gemini(clean_glosses, req.language)
    if llm_sentence:
        return TranslateSentenceResponse(
            sentence=llm_sentence,
            glosses=clean_glosses,
            source="llm",
        )

    fallback_sentence = translate_glosses_offline(clean_glosses)
    return TranslateSentenceResponse(
        sentence=fallback_sentence,
        glosses=clean_glosses,
        source="fallback",
    )


@app.get("/dataset-status")
def dataset_status() -> dict[str, Any]:
    counts = _get_recorded_word_counts()
    ready_words = [w for w, c in counts.items() if c >= 3]
    return {
        "words": counts,
        "total_clips": sum(counts.values()),
        "ready_words": ready_words,
        "can_train": len(ready_words) >= 2,
    }


@app.post("/record-sample")
def record_sample(req: RecordSampleRequest) -> dict[str, Any]:
    clean_word = sanitize_word_name(req.word)
    if not clean_word:
        raise HTTPException(status_code=422, detail="Invalid word name.")

    # Reuse prepare_sequence sanitization (returns raw sanitized 30x159 before normalization)
    arr = np.zeros((state.seq_len, state.num_features), dtype=np.float32)
    frames = req.sequence[-state.seq_len :]
    start_row = state.seq_len - len(frames)
    for r_idx, frame in enumerate(frames):
        if not isinstance(frame, list):
            continue
        limit = min(len(frame), state.num_features)
        for c_idx in range(limit):
            val = frame[c_idx]
            if val is None:
                continue
            try:
                fval = float(val)
                if math.isfinite(fval):
                    arr[start_row + r_idx, c_idx] = fval
            except (TypeError, ValueError):
                continue

    word_dir = RECORDED_DIR / clean_word
    word_dir.mkdir(parents=True, exist_ok=True)
    out_file = word_dir / f"clip_{int(time.time() * 1000)}.npy"
    np.save(out_file, arr)

    counts = _get_recorded_word_counts()
    ready_words = [w for w, c in counts.items() if c >= 3]
    return {
        "status": "saved",
        "word": clean_word,
        "word_clips": counts.get(clean_word, 0),
        "words": counts,
        "total_clips": sum(counts.values()),
        "can_train": len(ready_words) >= 2,
    }


@app.post("/upload-sign-video")
async def upload_sign_video(
    word: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    clean_word = sanitize_word_name(word)
    if not clean_word:
        raise HTTPException(status_code=422, detail="Invalid word name.")
    if not files:
        raise HTTPException(status_code=422, detail="No video files uploaded.")

    word_dir = RECORDED_DIR / clean_word
    word_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    failed_files: list[str] = []

    for idx, upload in enumerate(files):
        original_name = upload.filename or f"video_{idx}.mp4"
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            failed_files.append(f"{original_name} (unsupported format)")
            await upload.close()
            continue

        tmp_path: Path | None = None
        try:
            content = await upload.read()
            if not content:
                failed_files.append(f"{original_name} (empty file)")
                continue
            if len(content) > MAX_UPLOAD_VIDEO_BYTES:
                failed_files.append(f"{original_name} (exceeds 25 MB limit)")
                continue

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)
            del content

            seq = extract_video_sequence(tmp_path, seq_len=state.seq_len)
            if seq.shape != (state.seq_len, state.num_features):
                raise ValueError(f"Unexpected extracted shape: {seq.shape}")

            # Verify at least one non-zero landmark frame was extracted
            if not np.any(np.abs(seq[:, :126]) > 1e-6):
                raise ValueError("No hands detected in video")

            out_file = word_dir / f"vid_{int(time.time() * 1000)}_{idx}.npy"
            np.save(out_file, seq.astype(np.float32, copy=False))
            saved_count += 1
        except Exception as exc:
            failed_files.append(f"{original_name} ({exc})")
        finally:
            await upload.close()
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            gc.collect()

    counts = _get_recorded_word_counts()
    total_clips_for_word = counts.get(clean_word, 0)

    return {
        "word": clean_word,
        "saved_count": saved_count,
        "failed_files": failed_files,
        "total_clips_for_word": total_clips_for_word,
    }


@app.delete("/recorded-words/{word}")
def delete_recorded_word(word: str) -> dict[str, Any]:
    clean_word = sanitize_word_name(word)
    target = RECORDED_DIR / clean_word
    if target.exists() and target.is_dir():
        shutil.rmtree(target)
    counts = _get_recorded_word_counts()
    ready_words = [w for w, c in counts.items() if c >= 3]
    return {
        "status": "deleted",
        "words": counts,
        "total_clips": sum(counts.values()),
        "can_train": len(ready_words) >= 2,
    }


@app.delete("/recorded-words")
def clear_recorded_words() -> dict[str, Any]:
    if RECORDED_DIR.exists():
        shutil.rmtree(RECORDED_DIR)
    return {
        "status": "cleared",
        "words": {},
        "total_clips": 0,
        "can_train": False,
    }


@app.post("/retrain-words")
def retrain_words() -> dict[str, Any]:
    try:
        summary = train_local_word_model(min_clips_per_word=3)
        # Immediately hot-reload newly trained BiGRU into live memory
        state.load()
        return summary
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"On-server training is disabled in lightweight cloud mode ({exc}). "
                "Train locally with backend/requirements-train.txt and push backend/models/ to GitHub."
            ),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training error: {exc}") from exc
