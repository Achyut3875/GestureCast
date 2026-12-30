import { type Point3D } from './gestureClassifier';

const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export const WORD_SEQ_LEN = 30;
export const WORD_NUM_FEATURES = 159;
export const UPPER_BODY_POSE_INDICES = [
  0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
] as const;

export type BackendConnectionStatus =
  | 'connecting'
  | 'connected'
  | 'no-model'
  | 'offline';

export interface BackendHealth {
  status: BackendConnectionStatus;
  modelLoaded: boolean;
  seqLen: number;
  numFeatures: number;
  numClasses: number;
  classes: string[];
  valAccuracy: number | null;
  geminiEnabled: boolean;
  message?: string;
}

export interface TopKWord {
  word: string;
  confidence: number;
}

export interface WordPredictionResult {
  word: string;
  confidence: number;
  top_k: TopKWord[];
}

export interface TranslateSentenceResult {
  sentence: string;
  glosses: string[];
  source: 'llm' | 'fallback';
}

interface HealthPayload {
  status?: string;
  model_loaded?: boolean;
  seq_len?: number;
  num_features?: number;
  num_classes?: number;
  classes?: string[];
  val_accuracy?: number | null;
  gemini_enabled?: boolean;
  message?: string;
}

function safeCoord(val: number | undefined): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : 0.0;
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export interface PosePoint3D extends Point3D {
  visibility?: number;
}

function writeHand(target: number[], offset: number, hand: Point3D[] | null): void {
  if (!hand || hand.length < 21) return;
  for (let i = 0; i < 21; i++) {
    const p = hand[i];
    target[offset + i * 3] = safeCoord(p?.x);
    target[offset + i * 3 + 1] = safeCoord(p?.y);
    target[offset + i * 3 + 2] = safeCoord(p?.z);
  }
}

/**
 * Extracts a single 159-float holistic feature frame in the exact training order:
 * - Left Hand landmarks 0..20 (x, y, z -> indices 0..62)
 * - Right Hand landmarks 0..20 (x, y, z -> indices 63..125)
 * - Upper-body Pose [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] (x, y, z -> indices 126..158)
 *
 * NOTE on handedness: WebcamStage feeds UNMIRRORED video frames to MediaPipe
 * (mirroring is CSS-only). PoseLandmarker uses true anatomical sides (pose[15] = left wrist,
 * pose[16] = right wrist), matching Python mp.solutions.holistic. HandLandmarker, however,
 * assumes a mirrored selfie image and therefore INVERTS "Left"/"Right" on unmirrored frames.
 * We match detected hands to anatomical Pose wrists first, and invert HandLandmarker's
 * selfie-assumed label as fallback when Pose is unavailable.
 */
export function buildHolisticFrameVector(
  hands: Point3D[][],
  handednessLabels: string[],
  poseLandmarks: PosePoint3D[] | null
): number[] {
  const frame = new Array<number>(WORD_NUM_FEATURES).fill(0.0);

  let leftHand: Point3D[] | null = null;
  let rightHand: Point3D[] | null = null;

  const hasPoseWrists = Boolean(poseLandmarks && poseLandmarks.length > 16);

  if (hands.length === 1 && hands[0].length >= 21) {
    if (hasPoseWrists && poseLandmarks) {
      const w = hands[0][0];
      const dLeft = Math.hypot(w.x - poseLandmarks[15].x, w.y - poseLandmarks[15].y);
      const dRight = Math.hypot(w.x - poseLandmarks[16].x, w.y - poseLandmarks[16].y);
      if (dLeft <= dRight) leftHand = hands[0];
      else rightHand = hands[0];
    } else {
      // Invert HandLandmarker's selfie-mode label on unmirrored video
      const label = (handednessLabels[0] ?? '').toLowerCase();
      if (label === 'left') rightHand = hands[0];
      else if (label === 'right') leftHand = hands[0];
      else rightHand = hands[0];
    }
  } else if (hands.length >= 2 && hands[0].length >= 21 && hands[1].length >= 21) {
    if (hasPoseWrists && poseLandmarks) {
      // Optimal 1-to-1 assignment minimizing wrist-to-pose-wrist distance
      const d0L = Math.hypot(
        hands[0][0].x - poseLandmarks[15].x,
        hands[0][0].y - poseLandmarks[15].y
      );
      const d0R = Math.hypot(
        hands[0][0].x - poseLandmarks[16].x,
        hands[0][0].y - poseLandmarks[16].y
      );
      const d1L = Math.hypot(
        hands[1][0].x - poseLandmarks[15].x,
        hands[1][0].y - poseLandmarks[15].y
      );
      const d1R = Math.hypot(
        hands[1][0].x - poseLandmarks[16].x,
        hands[1][0].y - poseLandmarks[16].y
      );

      if (d0L + d1R <= d1L + d0R) {
        leftHand = hands[0];
        rightHand = hands[1];
      } else {
        leftHand = hands[1];
        rightHand = hands[0];
      }
    } else {
      // Invert HandLandmarker's selfie-mode labels on unmirrored video
      const lIdx = handednessLabels.findIndex((h) => h.toLowerCase() === 'right');
      const rIdx = handednessLabels.findIndex((h) => h.toLowerCase() === 'left');
      if (lIdx !== -1 && rIdx !== -1 && lIdx !== rIdx) {
        leftHand = hands[lIdx];
        rightHand = hands[rIdx];
      } else if (hands[0][0].x >= hands[1][0].x) {
        // In unmirrored camera view, signer's anatomical left hand has larger X
        leftHand = hands[0];
        rightHand = hands[1];
      } else {
        leftHand = hands[1];
        rightHand = hands[0];
      }
    }
  }

  writeHand(frame, 0, leftHand);
  writeHand(frame, 63, rightHand);

  if (poseLandmarks && poseLandmarks.length > 20) {
    for (let i = 0; i < UPPER_BODY_POSE_INDICES.length; i++) {
      const idx = UPPER_BODY_POSE_INDICES[i];
      const p = poseLandmarks[idx];
      const base = 126 + i * 3;
      // Pass all 11 upper-body pose landmarks cleanly (matches Kaggle extract_sequence 1:1;
      // backend shoulder_v1 normalizes X,Y by shoulder width and zeroes Pose Z).
      frame[base] = safeCoord(p?.x);
      frame[base + 1] = safeCoord(p?.y);
      frame[base + 2] = clamp(safeCoord(p?.z), -1.5, 1.5);
    }
  }

  return frame;
}

/**
 * Checks FastAPI backend reachability and word GRU model readiness.
 */
export async function checkBackendHealth(): Promise<BackendHealth> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 8000);

  try {
    const res = await fetch(`${API_BASE}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!res.ok) {
      return {
        status: 'offline',
        modelLoaded: false,
        seqLen: WORD_SEQ_LEN,
        numFeatures: WORD_NUM_FEATURES,
        numClasses: 0,
        classes: [],
        valAccuracy: null,
        geminiEnabled: false,
      };
    }

    const data = (await res.json()) as HealthPayload;
    const modelLoaded = Boolean(data.model_loaded);
    const classes = Array.isArray(data.classes) ? data.classes : [];
    return {
      status: modelLoaded ? 'connected' : 'no-model',
      modelLoaded,
      seqLen: typeof data.seq_len === 'number' ? data.seq_len : WORD_SEQ_LEN,
      numFeatures:
        typeof data.num_features === 'number'
          ? data.num_features
          : WORD_NUM_FEATURES,
      numClasses:
        typeof data.num_classes === 'number' ? data.num_classes : classes.length,
      classes,
      valAccuracy:
        typeof data.val_accuracy === 'number' ? data.val_accuracy : null,
      geminiEnabled: Boolean(data.gemini_enabled),
      message: data.message,
    };
  } catch {
    return {
      status: 'offline',
      modelLoaded: false,
      seqLen: WORD_SEQ_LEN,
      numFeatures: WORD_NUM_FEATURES,
      numClasses: 0,
      classes: [],
      valAccuracy: null,
      geminiEnabled: false,
    };
  } finally {
    window.clearTimeout(timeoutId);
  }
}

/**
 * Sends a 30x159 rolling holistic landmark buffer to POST /predict-word.
 */
export async function predictWordSequence(
  sequence: number[][]
): Promise<WordPredictionResult | null> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 5000);

  try {
    const res = await fetch(`${API_BASE}/predict-word`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sequence }),
      signal: controller.signal,
    });
    if (!res.ok) return null;

    const data = (await res.json()) as Partial<WordPredictionResult>;
    if (typeof data.word !== 'string' || typeof data.confidence !== 'number') {
      return null;
    }

    return {
      word: data.word,
      confidence: data.confidence,
      top_k: Array.isArray(data.top_k) ? data.top_k : [],
    };
  } catch {
    return null;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

/**
 * Sends accumulated ISL glosses to POST /translate-sentence.
 * Falls back cleanly client-side if the Python server is unreachable.
 */
export async function translateGlossSentence(
  glosses: string[],
  language: 'en' | 'hi' | 'or' = 'en'
): Promise<TranslateSentenceResult> {
  const clean = glosses.map((g) => g.trim()).filter(Boolean);
  if (clean.length === 0) {
    return { sentence: '', glosses: [], source: 'fallback' };
  }

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 8000);

  try {
    const res = await fetch(`${API_BASE}/translate-sentence`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ glosses: clean, language }),
      signal: controller.signal,
    });
    if (res.ok) {
      const data = (await res.json()) as Partial<TranslateSentenceResult>;
      if (typeof data.sentence === 'string' && data.sentence.trim()) {
        return {
          sentence: data.sentence.trim(),
          glosses: Array.isArray(data.glosses) ? data.glosses : clean,
          source: data.source === 'llm' ? 'llm' : 'fallback',
        };
      }
    }
  } catch {
    // Offline local fallback below
  } finally {
    window.clearTimeout(timeoutId);
  }

  const formatted = clean
    .map((w) => (w.toLowerCase() === 'i' ? 'I' : w))
    .join(' ');
  const capitalized =
    formatted.charAt(0).toUpperCase() + formatted.slice(1);
  return {
    sentence: /[.!?]$/.test(capitalized) ? capitalized : `${capitalized}.`,
    glosses: clean,
    source: 'fallback',
  };
}

export interface RecordedDatasetStatus {
  words: Record<string, number>;
  total_clips: number;
  can_train: boolean;
}

export interface RetrainModelResult {
  status: string;
  num_classes: number;
  total_clips: number;
  val_accuracy: number;
  classes: string[];
  word_counts: Record<string, number>;
}

export interface UploadSignVideosResult {
  word: string;
  saved_count: number;
  failed_files: string[];
  total_clips_for_word: number;
}

export async function getRecordedDatasetStatus(): Promise<RecordedDatasetStatus | null> {
  try {
    const res = await fetch(`${API_BASE}/dataset-status`);
    if (!res.ok) return null;
    return (await res.json()) as RecordedDatasetStatus;
  } catch {
    return null;
  }
}

export async function saveRecordedSample(
  word: string,
  sequence: number[][]
): Promise<RecordedDatasetStatus | null> {
  try {
    const res = await fetch(`${API_BASE}/record-sample`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ word, sequence }),
    });
    if (!res.ok) return null;
    return (await res.json()) as RecordedDatasetStatus;
  } catch {
    return null;
  }
}

export async function uploadSignVideos(
  word: string,
  files: File[]
): Promise<UploadSignVideosResult> {
  const formData = new FormData();
  formData.append('word', word);
  for (const file of files) {
    formData.append('files', file);
  }

  const res = await fetch(`${API_BASE}/upload-sign-video`, {
    method: 'POST',
    body: formData,
  });

  const data = (await res.json()) as Partial<UploadSignVideosResult> & {
    detail?: string;
  };
  if (!res.ok) {
    throw new Error(data.detail || 'Failed to upload sign videos.');
  }

  return {
    word: typeof data.word === 'string' ? data.word : word,
    saved_count: typeof data.saved_count === 'number' ? data.saved_count : 0,
    failed_files: Array.isArray(data.failed_files) ? data.failed_files : [],
    total_clips_for_word:
      typeof data.total_clips_for_word === 'number'
        ? data.total_clips_for_word
        : 0,
  };
}

export async function deleteRecordedWord(
  word: string
): Promise<RecordedDatasetStatus | null> {
  try {
    const res = await fetch(
      `${API_BASE}/recorded-words/${encodeURIComponent(word)}`,
      { method: 'DELETE' }
    );
    if (!res.ok) return null;
    return (await res.json()) as RecordedDatasetStatus;
  } catch {
    return null;
  }
}

export async function clearRecordedWords(): Promise<RecordedDatasetStatus | null> {
  try {
    const res = await fetch(`${API_BASE}/recorded-words`, {
      method: 'DELETE',
    });
    if (!res.ok) return null;
    return (await res.json()) as RecordedDatasetStatus;
  } catch {
    return null;
  }
}

export async function retrainLocalWordModel(): Promise<RetrainModelResult> {
  const res = await fetch(`${API_BASE}/retrain-words`, {
    method: 'POST',
  });
  const data = (await res.json()) as Partial<RetrainModelResult> & {
    detail?: string;
  };
  if (!res.ok) {
    throw new Error(data.detail || 'Failed to train local BiGRU model.');
  }
  return data as RetrainModelResult;
}

