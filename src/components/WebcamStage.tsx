import {
  type MutableRefObject,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  AlertCircle,
  Camera,
  CameraOff,
  Check,
  Hand,
  Loader2,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  type ClassificationResult,
  type Point3D,
  classifyBuiltInGesture,
} from '../utils/gestureClassifier';
import {
  type FaceCueState,
  FaceCueTracker,
  LEFT_EYEBROW_INDICES,
  MOUTH_OUTER_INDICES,
  RIGHT_EYEBROW_INDICES,
} from '../utils/faceCues';
import { type CustomSign, classifyWithKNN } from '../utils/knnTrainer';
import {
  WORD_SEQ_LEN,
  type WordPredictionResult,
  buildHolisticFrameVector,
  predictWordSequence,
} from '../utils/apiClassifier';

const MEDIAPIPE_WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const HAND_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const UPPER_POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

const UPPER_POSE_JOINTS = [0, 11, 12, 13, 14, 15, 16];
const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

const HOLD_DURATION_MS = 700;
const JITTER_GRACE_MS = 140;
const UNLOCK_NO_HAND_MS = 260;
const UNLOCK_NEUTRAL_MS = 320;
const WORD_FRAME_SAMPLE_MS = 65; // ~15 FPS -> 30 frames span ~2.0s
const WORD_BUFFER_RESET_NO_HAND_MS = 1200;
const WORD_PREDICT_INTERVAL_MS = 480;
const CONTINUOUS_MIN_HAND_RATIO = 0.6;
const FRAMING_BADGE_INTERVAL_MS = 250; // ~4 Hz React status pill update

type FramingState = 'ok' | 'adjust';

export type StudioMode = 'translate' | 'teach' | 'practice' | 'twoway';
export type RecognitionMode = 'isl-words' | 'quick-signs';

export type TrackingStatus =
  | 'idle'
  | 'loading-model'
  | 'starting-camera'
  | 'no-hand'
  | 'tracking'
  | 'error';

export type LightingQuality = 'good' | 'low-light' | 'low-contrast';

export interface TelemetryData {
  fps: number;
  handConfidence: number | null;
  delegate: 'GPU' | 'CPU';
  faceActive: boolean;
  faceCue: FaceCueState;
  lighting: LightingQuality;
  handsCount: number;
}

export interface ActiveDetection {
  label: string;
  confidence: number;
  source: 'builtin' | 'custom';
  emoji?: string;
  progress: number;
  locked: boolean;
}

interface WebcamStageProps {
  mode: StudioMode;
  recognitionMode: RecognitionMode;
  backendModelLoaded: boolean;
  onBackendOffline?: () => void;
  onWordPrediction: (
    result: WordPredictionResult | null,
    bufferSize: number,
    isSegmentedCapture?: boolean
  ) => void;
  captureTriggerId?: number;
  onCaptureStateChange?: (capturing: boolean, progress: number) => void;
  onHandsPresenceChange: (hasHands: boolean) => void;
  customSigns: CustomSign[];
  latestLandmarksRef: MutableRefObject<Point3D[] | null>;
  latestHolisticFrameRef?: MutableRefObject<number[] | null>;
  isCameraActive: boolean;
  onCameraActiveChange: (active: boolean) => void;
  onStatusChange: (status: TrackingStatus) => void;
  onTelemetryChange: (telemetry: TelemetryData) => void;
  onActiveGestureChange: (detection: ActiveDetection | null) => void;
  onGestureConfirmed: (
    result: ClassificationResult,
    via?: 'hand' | 'head-cue'
  ) => void;
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  indices: number[],
  width: number,
  height: number
) {
  ctx.beginPath();
  for (let i = 0; i < indices.length; i++) {
    const pt = landmarks[indices[i]];
    if (!pt) continue;
    const x = (1 - pt.x) * width;
    const y = pt.y * height;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function isInsideFrame(x: number, y: number, min = 0.03, max = 0.97): boolean {
  return x >= min && x <= max && y >= min && y <= max;
}

function evaluatePoseFraming(
  poseLandmarks: NormalizedLandmark[] | undefined
): FramingState {
  if (!poseLandmarks || poseLandmarks.length <= 16) return 'adjust';

  const leftShoulder = poseLandmarks[11];
  const rightShoulder = poseLandmarks[12];
  const leftWrist = poseLandmarks[15];
  const rightWrist = poseLandmarks[16];

  if (!leftShoulder || !rightShoulder) return 'adjust';

  const lsVis = leftShoulder.visibility ?? 1;
  const rsVis = rightShoulder.visibility ?? 1;
  if (lsVis < 0.4 || rsVis < 0.4) return 'adjust';

  if (
    !isInsideFrame(leftShoulder.x, leftShoulder.y) ||
    !isInsideFrame(rightShoulder.x, rightShoulder.y)
  ) {
    return 'adjust';
  }

  const shoulderDist = Math.hypot(
    leftShoulder.x - rightShoulder.x,
    leftShoulder.y - rightShoulder.y
  );
  if (shoulderDist < 0.18 || shoulderDist > 0.55) {
    return 'adjust';
  }

  const lwOk =
    Boolean(leftWrist) &&
    (leftWrist.visibility ?? 1) >= 0.3 &&
    isInsideFrame(leftWrist.x, leftWrist.y);
  const rwOk =
    Boolean(rightWrist) &&
    (rightWrist.visibility ?? 1) >= 0.3 &&
    isInsideFrame(rightWrist.x, rightWrist.y);

  return lwOk || rwOk ? 'ok' : 'adjust';
}

function frameHasHand(frame: number[]): boolean {
  for (let i = 0; i < 126; i++) {
    if (Math.abs(frame[i]) > 1e-6) return true;
  }
  return false;
}

function drawFramingSilhouette(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  framing: FramingState
) {
  const color = framing === 'ok' ? '#22c55e' : '#f59e0b';
  const strokeAlpha = framing === 'ok' ? 0.48 : 0.58;
  const fillAlpha = framing === 'ok' ? 0.04 : 0.05;

  const cx = width * 0.5;
  const headRx = Math.min(width * 0.088, height * 0.155);
  const headRy = headRx * 1.24;
  const headCy = height * 0.27;

  const shoulderHalfW = Math.min(width * 0.26, height * 0.45);
  const shoulderTopY = headCy + headRy + height * 0.04;
  const torsoBottomY = height * 0.94;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = Math.max(2, width * 0.0022);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.setLineDash([Math.max(8, width * 0.01), Math.max(6, width * 0.0075)]);

  // Subtle head oval
  ctx.globalAlpha = fillAlpha;
  ctx.beginPath();
  ctx.ellipse(cx, headCy, headRx, headRy, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.globalAlpha = strokeAlpha;
  ctx.beginPath();
  ctx.ellipse(cx, headCy, headRx, headRy, 0, 0, Math.PI * 2);
  ctx.stroke();

  // Upper-torso / shoulders arc + framing box
  ctx.beginPath();
  ctx.moveTo(cx - shoulderHalfW, torsoBottomY);
  ctx.lineTo(cx - shoulderHalfW, shoulderTopY + height * 0.12);
  ctx.quadraticCurveTo(
    cx - shoulderHalfW,
    shoulderTopY,
    cx - shoulderHalfW * 0.55,
    shoulderTopY
  );
  ctx.lineTo(cx + shoulderHalfW * 0.55, shoulderTopY);
  ctx.quadraticCurveTo(
    cx + shoulderHalfW,
    shoulderTopY,
    cx + shoulderHalfW,
    shoulderTopY + height * 0.12
  );
  ctx.lineTo(cx + shoulderHalfW, torsoBottomY);
  ctx.stroke();

  // Subtle shoulder target markers (ideal shoulder_v1 span)
  ctx.setLineDash([]);
  ctx.globalAlpha = strokeAlpha * 0.75;
  const tickR = Math.max(3, width * 0.0035);
  for (const dir of [-1, 1]) {
    ctx.beginPath();
    ctx.arc(cx + dir * shoulderHalfW * 0.72, shoulderTopY + height * 0.04, tickR, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawUpperPoseOverlay(
  ctx: CanvasRenderingContext2D,
  poseLandmarks: NormalizedLandmark[],
  width: number,
  height: number
) {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(16, 185, 129, 0.36)';
  ctx.lineWidth = Math.max(2, width * 0.0022);

  ctx.beginPath();
  for (const [aIdx, bIdx] of UPPER_POSE_CONNECTIONS) {
    const a = poseLandmarks[aIdx];
    const b = poseLandmarks[bIdx];
    if (!a || !b) continue;
    ctx.moveTo((1 - a.x) * width, a.y * height);
    ctx.lineTo((1 - b.x) * width, b.y * height);
  }
  ctx.stroke();

  const r = Math.max(2.8, width * 0.0032);
  for (const idx of UPPER_POSE_JOINTS) {
    const p = poseLandmarks[idx];
    if (!p) continue;
    ctx.beginPath();
    ctx.arc((1 - p.x) * width, p.y * height, r, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(52, 211, 153, 0.65)';
    ctx.fill();
  }
  ctx.restore();
}

function drawFaceCuesOverlay(
  ctx: CanvasRenderingContext2D,
  faceLandmarks: NormalizedLandmark[],
  width: number,
  height: number,
  expression: FaceCueState['expression']
) {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const browColor =
    expression === 'question'
      ? '#fbbf24'
      : expression === 'urgent'
        ? '#f43f5e'
        : 'rgba(56, 189, 248, 0.42)';

  ctx.strokeStyle = browColor;
  ctx.shadowColor = browColor;
  ctx.shadowBlur = expression === 'neutral' ? 4 : 14;
  ctx.lineWidth =
    expression === 'neutral'
      ? Math.max(1.6, width * 0.0018)
      : Math.max(2.4, width * 0.0028);

  drawPolyline(ctx, faceLandmarks, LEFT_EYEBROW_INDICES, width, height);
  drawPolyline(ctx, faceLandmarks, RIGHT_EYEBROW_INDICES, width, height);

  ctx.strokeStyle =
    expression === 'urgent'
      ? 'rgba(244, 63, 94, 0.5)'
      : 'rgba(34, 211, 238, 0.24)';
  ctx.shadowBlur = 3;
  ctx.lineWidth = Math.max(1.2, width * 0.0014);
  drawPolyline(ctx, faceLandmarks, MOUTH_OUTER_INDICES, width, height);
  ctx.restore();
}

function drawHandSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  style: 'normal' | 'holding' | 'confirmed'
) {
  const primaryStroke =
    style === 'confirmed'
      ? '#34d399'
      : style === 'holding'
        ? '#22d3ee'
        : '#38bdf8';

  const glowColor =
    style === 'confirmed'
      ? 'rgba(52, 211, 153, 0.85)'
      : 'rgba(34, 211, 238, 0.78)';

  const getPt = (idx: number) => ({
    x: (1 - landmarks[idx].x) * width,
    y: landmarks[idx].y * height,
  });

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = primaryStroke;
  ctx.shadowColor = glowColor;
  ctx.shadowBlur = style === 'confirmed' ? 20 : 12;
  ctx.lineWidth = Math.max(2.4, width * 0.0034);

  ctx.beginPath();
  for (const [start, end] of HAND_CONNECTIONS) {
    const a = getPt(start);
    const b = getPt(end);
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
  }
  ctx.stroke();

  ctx.shadowBlur = 0;
  ctx.strokeStyle =
    style === 'confirmed'
      ? 'rgba(209, 250, 229, 0.9)'
      : 'rgba(224, 242, 254, 0.75)';
  ctx.lineWidth = Math.max(1.1, width * 0.0014);
  ctx.stroke();

  const baseRadius = Math.max(3.2, width * 0.0038);
  for (let i = 0; i < landmarks.length; i++) {
    const pt = getPt(i);
    const isTip = FINGERTIP_INDICES.has(i);
    const isWrist = i === 0;
    const r = isTip ? baseRadius * 1.4 : isWrist ? baseRadius * 1.25 : baseRadius;

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r + 2.4, 0, Math.PI * 2);
    ctx.fillStyle =
      style === 'confirmed'
        ? 'rgba(16, 185, 129, 0.35)'
        : isTip
          ? 'rgba(34, 211, 238, 0.38)'
          : 'rgba(56, 189, 248, 0.24)';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fillStyle = isTip
      ? style === 'confirmed'
        ? '#6ee7b7'
        : '#ffffff'
      : primaryStroke;
    ctx.fill();

    ctx.lineWidth = 1.4;
    ctx.strokeStyle = '#020617';
    ctx.stroke();
  }
  ctx.restore();
}

function measureLightingQuality(
  video: HTMLVideoElement,
  sampleCanvas: HTMLCanvasElement
): LightingQuality {
  const ctx = sampleCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return 'good';

  ctx.drawImage(video, 0, 0, sampleCanvas.width, sampleCanvas.height);
  const { data } = ctx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height);
  const pixelCount = data.length / 4;
  if (pixelCount === 0) return 'good';

  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < data.length; i += 4) {
    const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    sum += luma;
    sumSq += luma * luma;
  }

  const mean = sum / pixelCount;
  const variance = Math.max(0, sumSq / pixelCount - mean * mean);
  const stdDev = Math.sqrt(variance);

  if (mean < 50) return 'low-light';
  if (stdDev < 22) return 'low-contrast';
  return 'good';
}

export function WebcamStage({
  mode,
  recognitionMode,
  backendModelLoaded,
  onBackendOffline,
  onWordPrediction,
  captureTriggerId = 0,
  onCaptureStateChange,
  onHandsPresenceChange,
  customSigns,
  latestLandmarksRef,
  latestHolisticFrameRef,
  isCameraActive,
  onCameraActiveChange,
  onStatusChange,
  onTelemetryChange,
  onActiveGestureChange,
  onGestureConfirmed,
}: WebcamStageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lumaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const poseLandmarkerRef = useRef<PoseLandmarker | null>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const faceTrackerRef = useRef<FaceCueTracker>(new FaceCueTracker());

  const frameBufferRef = useRef<number[][]>([]);
  const captureFramesRef = useRef<number[][] | null>(null);
  const lastCaptureSampleAtRef = useRef(0);
  const lastBufferPushAtRef = useRef(0);
  const wordNoHandsSinceRef = useRef<number | null>(null);
  const wordPredictInFlightRef = useRef(false);
  const lastWordPredictAtRef = useRef(0);
  const consecutiveWordErrorsRef = useRef(0);
  const handsVisibleRef = useRef(false);

  const delegateRef = useRef<'GPU' | 'CPU'>('GPU');
  const rafRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef<number>(-1);
  const cameraWantedRef = useRef(isCameraActive);
  const startingRef = useRef(false);

  // Synced props refs
  const modeRef = useRef(mode);
  const recognitionModeRef = useRef(recognitionMode);
  const backendModelLoadedRef = useRef(backendModelLoaded);
  const onBackendOfflineRef = useRef(onBackendOffline);
  const onWordPredictionRef = useRef(onWordPrediction);
  const onCaptureStateChangeRef = useRef(onCaptureStateChange);
  const onHandsPresenceChangeRef = useRef(onHandsPresenceChange);
  const customSignsRef = useRef(customSigns);
  const onGestureConfirmedRef = useRef(onGestureConfirmed);
  const onActiveGestureChangeRef = useRef(onActiveGestureChange);
  const onStatusChangeRef = useRef(onStatusChange);
  const onTelemetryChangeRef = useRef(onTelemetryChange);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  useEffect(() => {
    recognitionModeRef.current = recognitionMode;
    frameBufferRef.current = [];
  }, [recognitionMode]);
  useEffect(() => {
    backendModelLoadedRef.current = backendModelLoaded;
  }, [backendModelLoaded]);
  useEffect(() => {
    onBackendOfflineRef.current = onBackendOffline;
  }, [onBackendOffline]);
  useEffect(() => {
    onWordPredictionRef.current = onWordPrediction;
  }, [onWordPrediction]);
  useEffect(() => {
    onCaptureStateChangeRef.current = onCaptureStateChange;
  }, [onCaptureStateChange]);
  useEffect(() => {
    onHandsPresenceChangeRef.current = onHandsPresenceChange;
  }, [onHandsPresenceChange]);
  useEffect(() => {
    customSignsRef.current = customSigns;
  }, [customSigns]);
  useEffect(() => {
    onGestureConfirmedRef.current = onGestureConfirmed;
  }, [onGestureConfirmed]);
  useEffect(() => {
    onActiveGestureChangeRef.current = onActiveGestureChange;
  }, [onActiveGestureChange]);
  useEffect(() => {
    onStatusChangeRef.current = onStatusChange;
  }, [onStatusChange]);
  useEffect(() => {
    onTelemetryChangeRef.current = onTelemetryChange;
  }, [onTelemetryChange]);

  useEffect(() => {
    if (captureTriggerId > 0 && streamRef.current) {
      captureFramesRef.current = [];
      lastCaptureSampleAtRef.current = 0;
      onCaptureStateChangeRef.current?.(true, 0);
    }
  }, [captureTriggerId]);

  const holdStateRef = useRef<{
    candidateLabel: string | null;
    candidateResult: ClassificationResult | null;
    startedAt: number;
    lastSeenAt: number;
    lockedLabel: string | null;
    noHandSince: number | null;
    neutralSince: number | null;
    confirmedFlashUntil: number;
  }>({
    candidateLabel: null,
    candidateResult: null,
    startedAt: 0,
    lastSeenAt: 0,
    lockedLabel: null,
    noHandSince: null,
    neutralSince: null,
    confirmedFlashUntil: 0,
  });

  const [status, setStatus] = useState<TrackingStatus>('idle');
  const [isStreamReady, setIsStreamReady] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [hudDetection, setHudDetection] = useState<ActiveDetection | null>(null);
  const [floatingNotice, setFloatingNotice] = useState<string | null>(null);
  const [framingStatus, setFramingStatus] = useState<FramingState | null>(null);

  const updateStatus = useCallback((next: TrackingStatus) => {
    setStatus(next);
    onStatusChangeRef.current(next);
  }, []);

  const flashNotice = useCallback((msg: string) => {
    setFloatingNotice(msg);
    window.setTimeout(() => {
      setFloatingNotice((cur) => (cur === msg ? null : cur));
    }, 1200);
  }, []);

  const ensureModels = useCallback(async () => {
    if (handLandmarkerRef.current) return;

    updateStatus('loading-model');
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

    try {
      handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: HAND_LANDMARKER_MODEL_URL,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      delegateRef.current = 'GPU';
    } catch {
      handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: HAND_LANDMARKER_MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      delegateRef.current = 'CPU';
    }

    if (!poseLandmarkerRef.current) {
      try {
        poseLandmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: POSE_LANDMARKER_MODEL_URL,
            delegate: delegateRef.current,
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch {
        try {
          poseLandmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: POSE_LANDMARKER_MODEL_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
          });
        } catch {
          poseLandmarkerRef.current = null;
        }
      }
    }

    if (!faceLandmarkerRef.current) {
      try {
        faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: FACE_LANDMARKER_MODEL_URL,
            delegate: delegateRef.current,
          },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch {
        try {
          faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: FACE_LANDMARKER_MODEL_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
          });
        } catch {
          faceLandmarkerRef.current = null;
        }
      }
    }
  }, [updateStatus]);

  const stopCamera = useCallback(
    (preserveError = false) => {
      cameraWantedRef.current = false;
      startingRef.current = false;
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }

      latestLandmarksRef.current = null;
      if (latestHolisticFrameRef) latestHolisticFrameRef.current = null;
      frameBufferRef.current = [];
      captureFramesRef.current = null;
      handsVisibleRef.current = false;
      onHandsPresenceChangeRef.current(false);
      onWordPredictionRef.current(null, 0);
      onCaptureStateChangeRef.current?.(false, 0);
      faceTrackerRef.current.reset();

      holdStateRef.current = {
        candidateLabel: null,
        candidateResult: null,
        startedAt: 0,
        lastSeenAt: 0,
        lockedLabel: null,
        noHandSince: null,
        neutralSince: null,
        confirmedFlashUntil: 0,
      };

      setIsStreamReady(false);
      setHudDetection(null);
      setFramingStatus(null);
      onActiveGestureChangeRef.current(null);
      onCameraActiveChange(false);
      if (!preserveError) {
        setErrorMessage(null);
        updateStatus('idle');
      }
    },
    [latestLandmarksRef, onCameraActiveChange, updateStatus]
  );

  const startDetectionLoop = useCallback(() => {
    let lastHudPushAt = 0;
    let lastTelemetryPushAt = 0;
    let lastFramingPushAt = 0;
    let lastPushedFraming: FramingState | null = null;
    let lastLumaCheckAt = 0;
    let cachedLighting: LightingQuality = 'good';
    let currentTrackStatus: 'tracking' | 'no-hand' | null = null;
    let frameCounter = 0;
    let fpsWindowStart = performance.now();
    let currentFps = 0;
    let faceFrameSkip = 0;
    let lastPoseLandmarks: NormalizedLandmark[] | undefined;
    let lastFaceLandmarks: NormalizedLandmark[] | undefined;
    let lastFaceCue: FaceCueState = {
      faceDetected: false,
      expression: 'neutral',
      browRaiseScore: 0,
      browFurrowScore: 0,
      headGesture: null,
      label: 'No Face',
    };

    if (!lumaCanvasRef.current) {
      const c = document.createElement('canvas');
      c.width = 32;
      c.height = 18;
      lumaCanvasRef.current = c;
    }

    const tick = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const handLandmarker = handLandmarkerRef.current;

      if (!video || !canvas || !handLandmarker || !streamRef.current) {
        return;
      }

      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const nowMs = performance.now();
        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;

          frameCounter += 1;
          if (nowMs - fpsWindowStart >= 500) {
            currentFps = Math.round((frameCounter * 1000) / (nowMs - fpsWindowStart));
            frameCounter = 0;
            fpsWindowStart = nowMs;
          }

          if (nowMs - lastLumaCheckAt >= 750 && lumaCanvasRef.current) {
            lastLumaCheckAt = nowMs;
            cachedLighting = measureLightingQuality(video, lumaCanvasRef.current);
          }

          const handResult = handLandmarker.detectForVideo(video, nowMs);
          const detectedHands = handResult.landmarks ?? [];
          const primaryHand = detectedHands[0];
          const hasHands = detectedHands.length > 0;
          const rawHandScore = handResult.handedness?.[0]?.[0]?.score ?? null;

          if (hasHands !== handsVisibleRef.current) {
            handsVisibleRef.current = hasHands;
            onHandsPresenceChangeRef.current(hasHands);
          }

          const poseLandmarker = poseLandmarkerRef.current;
          const needPose =
            (modeRef.current === 'translate' &&
              recognitionModeRef.current === 'isl-words') ||
            modeRef.current === 'teach';
          if (poseLandmarker && needPose) {
            const poseResult = poseLandmarker.detectForVideo(video, nowMs);
            lastPoseLandmarks = poseResult.landmarks?.[0];
          } else {
            lastPoseLandmarks = undefined;
          }

          const faceLandmarker = faceLandmarkerRef.current;
          if (faceLandmarker) {
            faceFrameSkip = (faceFrameSkip + 1) % 2;
            if (faceFrameSkip === 0) {
              const faceResult = faceLandmarker.detectForVideo(video, nowMs);
              lastFaceLandmarks = faceResult.faceLandmarks?.[0];
              const blendshapes = faceResult.faceBlendshapes?.[0]?.categories;
              lastFaceCue = faceTrackerRef.current.update(
                lastFaceLandmarks,
                blendshapes,
                nowMs
              );

              if (
                modeRef.current === 'translate' &&
                recognitionModeRef.current === 'quick-signs' &&
                lastFaceCue.headGesture
              ) {
                if (lastFaceCue.headGesture === 'nod') {
                  onGestureConfirmedRef.current(
                    { id: 'yes', label: 'Yes', confidence: 0.91, source: 'builtin', emoji: '👍' },
                    'head-cue'
                  );
                  flashNotice('Head Nod → Yes');
                } else if (lastFaceCue.headGesture === 'shake') {
                  onGestureConfirmedRef.current(
                    { id: 'no', label: 'No', confidence: 0.91, source: 'builtin', emoji: '🤏' },
                    'head-cue'
                  );
                  flashNotice('Head Shake → No');
                }
              }
            }
          }

          const framingNow: FramingState | null = needPose
            ? evaluatePoseFraming(lastPoseLandmarks)
            : null;

          if (nowMs - lastFramingPushAt >= FRAMING_BADGE_INTERVAL_MS) {
            lastFramingPushAt = nowMs;
            if (framingNow !== lastPushedFraming) {
              lastPushedFraming = framingNow;
              setFramingStatus(framingNow);
            }
          }

          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (framingNow) {
              drawFramingSilhouette(ctx, canvas.width, canvas.height, framingNow);
            }
            if (lastPoseLandmarks && lastPoseLandmarks.length > 20) {
              drawUpperPoseOverlay(ctx, lastPoseLandmarks, canvas.width, canvas.height);
            }
            if (lastFaceLandmarks && lastFaceLandmarks.length > 400) {
              drawFaceCuesOverlay(
                ctx,
                lastFaceLandmarks,
                canvas.width,
                canvas.height,
                lastFaceCue.expression
              );
            }
          }

          const hs = holdStateRef.current;
          const normalizedHands: Point3D[][] = detectedHands.map((hand) =>
            hand.map((p) => ({ x: p.x, y: p.y, z: p.z }))
          );
          const handednessLabels: string[] = (handResult.handedness ?? []).map(
            (h) => h?.[0]?.categoryName ?? ''
          );
          const posePoints = lastPoseLandmarks
            ? lastPoseLandmarks.map((p) => ({
                x: p.x,
                y: p.y,
                z: p.z,
                visibility: p.visibility,
              }))
            : null;

          // Always expose latest 159-float holistic frame for Teach tab Word Recorder
          if (latestHolisticFrameRef && needPose) {
            latestHolisticFrameRef.current = buildHolisticFrameVector(
              normalizedHands,
              handednessLabels,
              posePoints
            );
          }

          // Rolling 30-frame holistic buffer OR 2-second segmented capture in ISL BiGRU mode
          if (
            modeRef.current === 'translate' &&
            recognitionModeRef.current === 'isl-words'
          ) {
            if (captureFramesRef.current !== null) {
              if (nowMs - lastCaptureSampleAtRef.current >= WORD_FRAME_SAMPLE_MS) {
                lastCaptureSampleAtRef.current = nowMs;
                const frameVec = buildHolisticFrameVector(
                  normalizedHands,
                  handednessLabels,
                  posePoints
                );
                captureFramesRef.current.push(frameVec);
                const count = captureFramesRef.current.length;
                onCaptureStateChangeRef.current?.(true, count / WORD_SEQ_LEN);

                if (count >= WORD_SEQ_LEN) {
                  const clip = captureFramesRef.current.slice(0, WORD_SEQ_LEN);
                  captureFramesRef.current = null;
                  onCaptureStateChangeRef.current?.(false, 1);

                  if (backendModelLoadedRef.current) {
                    wordPredictInFlightRef.current = true;
                    void predictWordSequence(clip)
                      .then((pred) => {
                        if (pred) {
                          consecutiveWordErrorsRef.current = 0;
                          onWordPredictionRef.current(pred, WORD_SEQ_LEN, true);
                          flashNotice(
                            `Captured: ${pred.word} (${Math.round(pred.confidence * 100)}%)`
                          );
                        }
                      })
                      .finally(() => {
                        wordPredictInFlightRef.current = false;
                      });
                  }
                }
              }
            } else {
              const buf = frameBufferRef.current;

              if (!hasHands) {
                if (wordNoHandsSinceRef.current === null) {
                  wordNoHandsSinceRef.current = nowMs;
                } else if (
                  buf.length > 0 &&
                  nowMs - wordNoHandsSinceRef.current >= WORD_BUFFER_RESET_NO_HAND_MS
                ) {
                  buf.length = 0;
                  onWordPredictionRef.current(null, 0);
                }
              } else {
                wordNoHandsSinceRef.current = null;
                if (nowMs - lastBufferPushAtRef.current >= WORD_FRAME_SAMPLE_MS) {
                  lastBufferPushAtRef.current = nowMs;
                  const frameVec = buildHolisticFrameVector(
                    normalizedHands,
                    handednessLabels,
                    posePoints
                  );
                  buf.push(frameVec);
                  if (buf.length > WORD_SEQ_LEN) {
                    buf.shift();
                  }
                }
              }

              if (
                hasHands &&
                backendModelLoadedRef.current &&
                buf.length >= WORD_SEQ_LEN &&
                !wordPredictInFlightRef.current &&
                nowMs - lastWordPredictAtRef.current >= WORD_PREDICT_INTERVAL_MS
              ) {
                const snapshot = buf.slice(-WORD_SEQ_LEN);
                let handFrameCount = 0;
                for (let i = 0; i < snapshot.length; i++) {
                  if (frameHasHand(snapshot[i])) handFrameCount += 1;
                }

                if (handFrameCount / snapshot.length >= CONTINUOUS_MIN_HAND_RATIO) {
                  lastWordPredictAtRef.current = nowMs;
                  wordPredictInFlightRef.current = true;

                  void predictWordSequence(snapshot)
                    .then((pred) => {
                      if (pred) {
                        consecutiveWordErrorsRef.current = 0;
                        onWordPredictionRef.current(
                          pred,
                          frameBufferRef.current.length,
                          false
                        );
                      } else {
                        consecutiveWordErrorsRef.current += 1;
                        if (consecutiveWordErrorsRef.current >= 3) {
                          onBackendOfflineRef.current?.();
                        }
                      }
                    })
                    .finally(() => {
                      wordPredictInFlightRef.current = false;
                    });
                } else if (nowMs - lastHudPushAt >= 120) {
                  onWordPredictionRef.current(null, buf.length);
                }
              } else if (nowMs - lastHudPushAt >= 120) {
                onWordPredictionRef.current(null, buf.length);
              }
            }
          }

          if (primaryHand && primaryHand.length === 21) {
            latestLandmarksRef.current = normalizedHands[0];
            hs.noHandSince = null;

            if (currentTrackStatus !== 'tracking') {
              currentTrackStatus = 'tracking';
              updateStatus('tracking');
            }

            let nextHud: ActiveDetection | null = null;
            const useQuickSigns =
              modeRef.current === 'translate' &&
              (recognitionModeRef.current === 'quick-signs' ||
                !backendModelLoadedRef.current);

            if (useQuickSigns) {
              const classification =
                classifyWithKNN(latestLandmarksRef.current, customSignsRef.current) ??
                classifyBuiltInGesture(latestLandmarksRef.current);

              if (classification) {
                hs.neutralSince = null;

                if (hs.lockedLabel === classification.label) {
                  nextHud = { ...classification, progress: 1, locked: true };
                } else {
                  if (hs.lockedLabel && hs.lockedLabel !== classification.label) {
                    hs.lockedLabel = null;
                  }

                  if (hs.candidateLabel === classification.label) {
                    hs.lastSeenAt = nowMs;
                    hs.candidateResult = classification;
                    const progress = Math.min(
                      1,
                      (nowMs - hs.startedAt) / HOLD_DURATION_MS
                    );

                    if (progress >= 1) {
                      hs.lockedLabel = classification.label;
                      hs.candidateLabel = null;
                      hs.candidateResult = null;
                      hs.confirmedFlashUntil = nowMs + 550;

                      onGestureConfirmedRef.current(classification, 'hand');
                      flashNotice(`Added: ${classification.label}`);
                      nextHud = { ...classification, progress: 1, locked: true };
                    } else {
                      nextHud = { ...classification, progress, locked: false };
                    }
                  } else {
                    hs.candidateLabel = classification.label;
                    hs.candidateResult = classification;
                    hs.startedAt = nowMs;
                    hs.lastSeenAt = nowMs;
                    nextHud = { ...classification, progress: 0.04, locked: false };
                  }
                }
              } else {
                if (
                  hs.candidateLabel &&
                  hs.candidateResult &&
                  nowMs - hs.lastSeenAt <= JITTER_GRACE_MS
                ) {
                  const progress = Math.min(
                    1,
                    (nowMs - hs.startedAt) / HOLD_DURATION_MS
                  );
                  nextHud = { ...hs.candidateResult, progress, locked: false };
                } else {
                  hs.candidateLabel = null;
                  hs.candidateResult = null;
                }

                if (hs.lockedLabel) {
                  if (hs.neutralSince === null) {
                    hs.neutralSince = nowMs;
                  } else if (nowMs - hs.neutralSince >= UNLOCK_NEUTRAL_MS) {
                    hs.lockedLabel = null;
                    hs.neutralSince = null;
                  }
                }
              }
            } else {
              hs.candidateLabel = null;
              hs.candidateResult = null;
            }

            if (ctx) {
              const skeletonStyle =
                nowMs < hs.confirmedFlashUntil
                  ? 'confirmed'
                  : nextHud && !nextHud.locked && nextHud.progress > 0.05
                    ? 'holding'
                    : 'normal';

              for (const hand of detectedHands) {
                drawHandSkeleton(ctx, hand, canvas.width, canvas.height, skeletonStyle);
              }
            }

            if (nowMs - lastHudPushAt >= 36) {
              lastHudPushAt = nowMs;
              setHudDetection(nextHud);
              onActiveGestureChangeRef.current(nextHud);
            }
          } else {
            latestLandmarksRef.current = null;
            if (currentTrackStatus !== 'no-hand') {
              currentTrackStatus = 'no-hand';
              updateStatus('no-hand');
            }

            hs.candidateLabel = null;
            hs.candidateResult = null;
            hs.neutralSince = null;

            if (hs.lockedLabel) {
              if (hs.noHandSince === null) {
                hs.noHandSince = nowMs;
              } else if (nowMs - hs.noHandSince >= UNLOCK_NO_HAND_MS) {
                hs.lockedLabel = null;
                hs.noHandSince = null;
              }
            }

            if (nowMs - lastHudPushAt >= 75) {
              lastHudPushAt = nowMs;
              setHudDetection(null);
              onActiveGestureChangeRef.current(null);
            }
          }

          if (nowMs - lastTelemetryPushAt >= 200) {
            lastTelemetryPushAt = nowMs;
            onTelemetryChangeRef.current({
              fps: currentFps,
              handConfidence:
                rawHandScore !== null ? Math.round(rawHandScore * 100) : null,
              delegate: delegateRef.current,
              faceActive: Boolean(faceLandmarkerRef.current && lastFaceCue.faceDetected),
              faceCue: lastFaceCue,
              lighting: cachedLighting,
              handsCount: detectedHands.length,
            });
          }
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
  }, [flashNotice, latestLandmarksRef, updateStatus]);

  const startCamera = useCallback(async () => {
    if (startingRef.current || streamRef.current) return;
    startingRef.current = true;
    cameraWantedRef.current = true;
    setErrorMessage(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      startingRef.current = false;
      setErrorMessage(
        'Webcam access is not supported in this browser context. Use HTTPS or localhost.'
      );
      onCameraActiveChange(false);
      updateStatus('error');
      return;
    }

    try {
      updateStatus('starting-camera');

      const [stream] = await Promise.all([
        navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        }),
        ensureModels(),
      ]);

      if (!cameraWantedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        startingRef.current = false;
        return;
      }

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      startingRef.current = false;
      setIsStreamReady(true);
      onCameraActiveChange(true);
      updateStatus('no-hand');
      startDetectionLoop();
    } catch (err) {
      stopCamera(true);
      const message =
        err instanceof DOMException && err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Please allow camera access in your browser address bar and try again.'
          : err instanceof DOMException && err.name === 'NotFoundError'
            ? 'No webcam was found on this device. Connect a camera and retry.'
            : err instanceof Error
              ? err.message
              : 'Unable to start camera or load MediaPipe vision models.';
      setErrorMessage(message);
      updateStatus('error');
    }
  }, [ensureModels, onCameraActiveChange, startDetectionLoop, stopCamera, updateStatus]);

  useEffect(() => {
    if (isCameraActive && !streamRef.current && !startingRef.current) {
      void startCamera();
    } else if (!isCameraActive && (streamRef.current || startingRef.current)) {
      stopCamera();
    }
  }, [isCameraActive, startCamera, stopCamera]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
      handLandmarkerRef.current?.close();
      poseLandmarkerRef.current?.close();
      faceLandmarkerRef.current?.close();
    };
  }, []);

  const ringSize = 66;
  const strokeWidth = 5;
  const radius = (ringSize - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const progress = hudDetection?.progress ?? 0;
  const dashOffset = circumference * (1 - progress);

  const statusPill = (() => {
    switch (status) {
      case 'loading-model':
        return {
          text: 'Loading Vision AI...',
          dotClass: 'bg-amber-400 animate-pulse',
          pillClass: 'border-amber-500/35 bg-slate-950/80 text-amber-200',
        };
      case 'starting-camera':
        return {
          text: 'Starting Camera...',
          dotClass: 'bg-cyan-400 animate-pulse',
          pillClass: 'border-cyan-500/35 bg-slate-950/80 text-cyan-200',
        };
      case 'tracking':
        return {
          text: 'Tracking Ready',
          dotClass: 'bg-emerald-400 shadow-[0_0_10px_#34d399]',
          pillClass: 'border-emerald-500/40 bg-slate-950/80 text-emerald-200',
        };
      case 'no-hand':
        return {
          text: 'No Hand Detected',
          dotClass: 'bg-slate-400',
          pillClass: 'border-slate-700/80 bg-slate-950/80 text-slate-300',
        };
      case 'error':
        return {
          text: 'Camera Error',
          dotClass: 'bg-rose-500',
          pillClass: 'border-rose-500/40 bg-slate-950/80 text-rose-200',
        };
      default:
        return {
          text: 'Camera Standby',
          dotClass: 'bg-slate-500',
          pillClass: 'border-slate-800 bg-slate-950/80 text-slate-400',
        };
    }
  })();

  return (
    <div
      className={`relative flex-1 min-h-[380px] w-full overflow-hidden rounded-3xl border bg-slate-900/70 shadow-2xl shadow-black/50 transition-colors ${
        status === 'tracking'
          ? 'border-cyan-500/40 shadow-cyan-950/40'
          : 'border-slate-800/80'
      }`}
    >
      <video
        ref={videoRef}
        playsInline
        muted
        className={`h-full w-full -scale-x-100 object-cover transition-opacity duration-300 ${
          isStreamReady ? 'opacity-100' : 'opacity-0'
        }`}
      />

      <canvas
        ref={canvasRef}
        className={`pointer-events-none absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${
          isStreamReady ? 'opacity-100' : 'opacity-0'
        }`}
      />

      {isStreamReady && (
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/75 via-transparent to-slate-950/40" />
      )}

      {/* Top-Left Clean Status Pill */}
      <div className="absolute left-4 top-4 z-20 flex flex-wrap items-center gap-2">
        <div
          className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-semibold tracking-wide backdrop-blur-md ${statusPill.pillClass}`}
        >
          <span className={`h-2 w-2 rounded-full ${statusPill.dotClass}`} />
          <span>{statusPill.text}</span>
        </div>

        {isStreamReady && mode === 'translate' && recognitionMode === 'isl-words' && (
          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold backdrop-blur-md ${
              backendModelLoaded
                ? 'border-emerald-400/35 bg-emerald-950/75 text-emerald-200'
                : 'border-amber-400/35 bg-amber-950/75 text-amber-200'
            }`}
          >
            <span>
              {backendModelLoaded
                ? 'ISL BiGRU · Holistic Tracking'
                : 'Backend Offline · Quick Signs Active'}
            </span>
          </div>
        )}
      </div>

      {isStreamReady && (
        <div className="absolute right-4 top-4 z-20">
          <button
            type="button"
            onClick={() => stopCamera()}
            className="inline-flex items-center gap-2 rounded-full border border-slate-700/80 bg-slate-950/80 px-3.5 py-1.5 text-xs font-medium text-slate-200 backdrop-blur-md transition hover:border-rose-500/50 hover:bg-rose-950/60 hover:text-rose-100 cursor-pointer"
          >
            <CameraOff className="h-3.5 w-3.5" />
            Stop
          </button>
        </div>
      )}

      {isStreamReady && framingStatus && (
        <div className="pointer-events-none absolute bottom-4 right-4 z-20">
          <div
            className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-bold tracking-wide backdrop-blur-md shadow-lg ${
              framingStatus === 'ok'
                ? 'border-[#22c55e]/55 bg-slate-950/80 text-[#22c55e]'
                : 'border-[#f59e0b]/55 bg-slate-950/85 text-[#f59e0b]'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                framingStatus === 'ok'
                  ? 'bg-[#22c55e] shadow-[0_0_8px_#22c55e]'
                  : 'bg-[#f59e0b] animate-pulse'
              }`}
            />
            <span>
              {framingStatus === 'ok'
                ? 'Framing OK'
                : 'Step back — keep shoulders visible'}
            </span>
          </div>
        </div>
      )}

      {/* Hold-to-Confirm HUD (Quick Signs / Custom KNN) */}
      {isStreamReady && mode === 'translate' && hudDetection && (
        <div className="pointer-events-none absolute bottom-5 left-1/2 z-20 -translate-x-1/2">
          <div
            className={`flex items-center gap-4 rounded-2xl border px-5 py-3 backdrop-blur-xl shadow-2xl transition-all duration-150 ${
              hudDetection.locked
                ? 'border-emerald-400/60 bg-emerald-950/80 shadow-emerald-500/20'
                : 'border-cyan-400/50 bg-slate-950/85 shadow-cyan-500/20'
            }`}
          >
            <div className="relative flex h-[66px] w-[66px] shrink-0 items-center justify-center">
              <svg width={ringSize} height={ringSize} className="-rotate-90" aria-hidden="true">
                <circle
                  cx={ringSize / 2}
                  cy={ringSize / 2}
                  r={radius}
                  fill="none"
                  stroke="rgba(148, 163, 184, 0.2)"
                  strokeWidth={strokeWidth}
                />
                <circle
                  cx={ringSize / 2}
                  cy={ringSize / 2}
                  r={radius}
                  fill="none"
                  stroke={hudDetection.locked ? '#34d399' : '#22d3ee'}
                  strokeWidth={strokeWidth}
                  strokeLinecap="round"
                  strokeDasharray={circumference}
                  strokeDashoffset={dashOffset}
                  className="transition-[stroke-dashoffset] duration-75 ease-linear"
                />
              </svg>
              <span className="absolute text-2xl leading-none">
                {hudDetection.locked ? (
                  <Check className="h-7 w-7 text-emerald-300 stroke-[3]" />
                ) : (
                  hudDetection.emoji ?? '✋'
                )}
              </span>
            </div>

            <div className="min-w-[160px] pr-1">
              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider ${
                    hudDetection.source === 'custom'
                      ? 'bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-400/30'
                      : 'bg-cyan-500/15 text-cyan-200 border border-cyan-400/30'
                  }`}
                >
                  {hudDetection.source === 'custom' && <Sparkles className="h-2.5 w-2.5" />}
                  {hudDetection.source === 'custom' ? 'Custom Sign' : 'Quick Sign'}
                </span>
                <span className="font-mono text-xs text-slate-400">
                  {Math.round(hudDetection.confidence * 100)}%
                </span>
              </div>
              <div className="mt-1 text-2xl sm:text-3xl font-extrabold tracking-tight text-white">
                {hudDetection.label}
              </div>
              <div className="text-xs font-medium text-slate-300">
                {hudDetection.locked
                  ? 'Added to gloss buffer'
                  : 'Hold steady to confirm...'}
              </div>
            </div>
          </div>
        </div>
      )}

      {isStreamReady && floatingNotice && !hudDetection && (
        <div className="pointer-events-none absolute bottom-5 left-1/2 z-20 -translate-x-1/2">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-400/50 bg-emerald-950/90 px-4 py-2 text-sm font-bold text-emerald-100 shadow-lg shadow-emerald-500/20 backdrop-blur-md">
            <Check className="h-4 w-4 text-emerald-400" />
            {floatingNotice}
          </div>
        </div>
      )}

      {/* Sleek Hero Overlay when camera is standby */}
      {!isStreamReady && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[radial-gradient(ellipse_at_top,_rgba(34,211,238,0.12),_rgba(2,6,23,0.97)_68%)] p-8 text-center">
          <div className="relative mb-6 flex h-20 w-20 items-center justify-center rounded-3xl border border-cyan-400/30 bg-slate-900/90 shadow-2xl shadow-cyan-500/15">
            {status === 'loading-model' || status === 'starting-camera' ? (
              <Loader2 className="h-9 w-9 animate-spin text-cyan-400" />
            ) : status === 'error' ? (
              <AlertCircle className="h-9 w-9 text-rose-400" />
            ) : (
              <>
                <span className="animate-pulse-ring absolute inset-0 rounded-3xl border border-cyan-400/40" />
                <Hand className="h-9 w-9 text-cyan-300" />
              </>
            )}
          </div>

          <h2 className="max-w-lg text-2xl sm:text-3xl font-extrabold tracking-tight text-white">
            {status === 'loading-model'
              ? 'Loading MediaPipe Vision AI...'
              : status === 'starting-camera'
                ? 'Opening Webcam...'
                : status === 'error'
                  ? 'Camera Permission Required'
                  : 'Real-Time Sign Language to Voice'}
          </h2>

          <p className="mt-2.5 max-w-md text-sm text-slate-400 leading-relaxed">
            {errorMessage
              ? errorMessage
              : status === 'loading-model'
                ? 'Initializing Hand, Pose, and Face landmark tracking locally in your browser.'
                : 'Start your webcam to translate ISL signs into natural English sentences and live spoken audio.'}
          </p>

          <button
            type="button"
            onClick={() => {
              if (isCameraActive) void startCamera();
              else onCameraActiveChange(true);
            }}
            disabled={status === 'loading-model' || status === 'starting-camera'}
            className="mt-6 inline-flex items-center gap-2.5 rounded-2xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-8 py-3.5 text-base font-extrabold text-slate-950 shadow-xl shadow-cyan-500/25 transition hover:brightness-110 active:scale-[0.98] disabled:opacity-60 cursor-pointer"
          >
            {status === 'loading-model' || status === 'starting-camera' ? (
              <>
                <Loader2 className="h-5 w-5 animate-spin" />
                Initializing...
              </>
            ) : (
              <>
                <Camera className="h-5 w-5" />
                {status === 'error' ? 'Retry Camera' : 'Start Camera'}
              </>
            )}
          </button>

          <div className="mt-6 inline-flex items-center gap-2 rounded-full border border-slate-800/90 bg-slate-900/60 px-4 py-1.5 text-xs text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            <span>MediaPipe Holistic · 97.6% ISL BiGRU · Instant Sentence Voice</span>
          </div>
        </div>
      )}
    </div>
  );
}
