import {
  type DragEvent,
  type MutableRefObject,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';
import {
  Brain,
  CheckCircle2,
  CircleDot,
  FileVideo,
  Hand,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
} from 'lucide-react';
import { type Point3D, normalizeLandmarks } from '../utils/gestureClassifier';
import { type CustomSign, createCustomSign } from '../utils/knnTrainer';
import {
  type RecordedDatasetStatus,
  WORD_SEQ_LEN,
  clearRecordedWords,
  deleteRecordedWord,
  getRecordedDatasetStatus,
  retrainLocalWordModel,
  saveRecordedSample,
  uploadSignVideos,
} from '../utils/apiClassifier';

interface TeachPanelProps {
  isCameraActive: boolean;
  backendReachable: boolean;
  onRequestStartCamera: () => void;
  latestLandmarksRef: MutableRefObject<Point3D[] | null>;
  latestHolisticFrameRef: MutableRefObject<number[] | null>;
  customSigns: CustomSign[];
  onAddCustomSign: (sign: CustomSign) => void;
  onDeleteCustomSign: (id: string) => void;
  onResetCustomSigns: () => void;
  onPreviewSpeak: (text: string) => void;
  onModelTrained: () => void;
  onGoToTranslate: (mode: 'isl-words' | 'quick-signs') => void;
}

const TARGET_KNN_SAMPLES = 25;
const KNN_INTERVAL_MS = 80;
const WORD_SAMPLE_INTERVAL_MS = 65; // 30 frames * 65ms ≈ 1.95s per clip

const STARTER_SENTENCE_WORDS = [
  'hello',
  'i',
  'sick',
  'hospital',
  'doctor',
  'medicine',
  'thankyou',
  'peace',
  'yes',
  'no',
  'help',
  'water',
];

const QUICK_KNN_PHRASES = [
  'Welcome Judges',
  'Good Morning',
  'Thank You',
  'Awesome!',
];

export function TeachPanel({
  isCameraActive,
  backendReachable,
  onRequestStartCamera,
  latestLandmarksRef,
  latestHolisticFrameRef,
  customSigns,
  onAddCustomSign,
  onDeleteCustomSign,
  onResetCustomSigns,
  onPreviewSpeak,
  onModelTrained,
  onGoToTranslate,
}: TeachPanelProps) {
  const [subMode, setSubMode] = useState<'bigru' | 'knn'>('bigru');

  // --- Personal BiGRU Word Recorder State ---
  const [wordName, setWordName] = useState('hello');
  const [dataset, setDataset] = useState<RecordedDatasetStatus>({
    words: {},
    total_clips: 0,
    can_train: false,
  });
  const [recPhase, setRecPhase] = useState<'idle' | 'countdown' | 'recording'>('idle');
  const [countdownNum, setCountdownNum] = useState(0);
  const [clipFrameCount, setClipFrameCount] = useState(0);
  const [burstProgress, setBurstProgress] = useState<{ current: number; total: number } | null>(
    null
  );
  const [isTraining, setIsTraining] = useState(false);
  const [isUploadingVideos, setIsUploadingVideos] = useState(false);
  const [uploadStatusText, setUploadStatusText] = useState<string | null>(null);
  const [isDraggingVideos, setIsDraggingVideos] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState<{
    type: 'success' | 'warning' | 'error';
    message: string;
  } | null>(null);
  const [trainResult, setTrainResult] = useState<{
    type: 'success' | 'error';
    message: string;
  } | null>(null);

  const recAbortRef = useRef(false);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  // --- Quick Static KNN State ---
  const knnIntervalRef = useRef<number | null>(null);
  const knnSamplesRef = useRef<number[][]>([]);
  const [knnPhrase, setKnnPhrase] = useState('');
  const [isCapturingKnn, setIsCapturingKnn] = useState(false);
  const [knnCapturedCount, setKnnCapturedCount] = useState(0);
  const [handVisible, setHandVisible] = useState(false);
  const [knnFeedback, setKnnFeedback] = useState<{
    type: 'success' | 'warning';
    message: string;
  } | null>(null);

  const refreshDataset = useCallback(async () => {
    const status = await getRecordedDatasetStatus();
    if (status) setDataset(status);
  }, []);

  useEffect(() => {
    void refreshDataset();
  }, [refreshDataset, backendReachable]);

  useEffect(() => {
    const poll = window.setInterval(() => {
      setHandVisible(Boolean(latestLandmarksRef.current));
    }, 150);
    return () => window.clearInterval(poll);
  }, [latestLandmarksRef]);

  const stopKnnCapture = useCallback(() => {
    if (knnIntervalRef.current !== null) {
      window.clearInterval(knnIntervalRef.current);
      knnIntervalRef.current = null;
    }
    setIsCapturingKnn(false);
  }, []);

  useEffect(() => {
    return () => {
      recAbortRef.current = true;
      stopKnnCapture();
    };
  }, [stopKnnCapture]);

  const sleep = (ms: number) =>
    new Promise<void>((resolve) => window.setTimeout(resolve, ms));

  const recordBurst = async (numClips: number) => {
    const targetWord = wordName.trim().toLowerCase();
    if (!targetWord) {
      setTrainResult({ type: 'error', message: 'Enter or select a word to record first.' });
      return;
    }
    if (!isCameraActive) {
      setTrainResult({ type: 'error', message: 'Start the camera first to record your sign.' });
      return;
    }

    recAbortRef.current = false;
    setTrainResult(null);
    setBurstProgress({ current: 0, total: numClips });

    for (let clipIdx = 0; clipIdx < numClips; clipIdx++) {
      if (recAbortRef.current) break;

      setBurstProgress({ current: clipIdx + 1, total: numClips });
      setRecPhase('countdown');

      // Short get-ready countdown: 2 beats before first clip, 1 quick beat between burst clips
      const beats = clipIdx === 0 ? 2 : 1;
      for (let b = beats; b >= 1; b--) {
        if (recAbortRef.current) break;
        setCountdownNum(b);
        await sleep(550);
      }
      if (recAbortRef.current) break;

      // Capture exact 30 holistic frames at ~15 FPS (~1.95s)
      setRecPhase('recording');
      setClipFrameCount(0);
      const frames: number[][] = [];

      while (frames.length < WORD_SEQ_LEN && !recAbortRef.current) {
        const vec = latestHolisticFrameRef.current;
        if (vec && vec.length === 159) {
          frames.push([...vec]);
          setClipFrameCount(frames.length);
        }
        await sleep(WORD_SAMPLE_INTERVAL_MS);
      }

      if (recAbortRef.current || frames.length < WORD_SEQ_LEN) break;

      const updated = await saveRecordedSample(targetWord, frames);
      if (updated) {
        setDataset(updated);
      } else {
        setTrainResult({
          type: 'error',
          message: 'Could not reach FastAPI backend (port 8000) to save clip.',
        });
        break;
      }
    }

    setRecPhase('idle');
    setClipFrameCount(0);
    setBurstProgress(null);
  };

  const handleStopRecording = () => {
    recAbortRef.current = true;
    setRecPhase('idle');
    setBurstProgress(null);
    setClipFrameCount(0);
  };

  const handleVideoFilesUpload = async (fileList: FileList | File[]) => {
    const targetWord = wordName.trim().toLowerCase();
    if (!targetWord) {
      setUploadFeedback({
        type: 'error',
        message: 'Enter or select a word first before uploading videos.',
      });
      return;
    }

    const acceptedExt = /\.(mp4|mov|webm)$/i;
    const files = Array.from(fileList).filter((f) => acceptedExt.test(f.name));
    if (files.length === 0) {
      setUploadFeedback({
        type: 'error',
        message: 'Please select .mp4, .mov, or .webm video files.',
      });
      return;
    }

    setIsUploadingVideos(true);
    setUploadFeedback(null);
    setUploadStatusText(
      `Extracting landmarks from ${files.length} video${files.length > 1 ? 's' : ''} for "${targetWord}"...`
    );

    try {
      const result = await uploadSignVideos(targetWord, files);
      await refreshDataset();

      if (result.saved_count > 0 && result.failed_files.length === 0) {
        setUploadFeedback({
          type: 'success',
          message: `Saved ${result.saved_count} clip${result.saved_count > 1 ? 's' : ''} for "${result.word}" (${result.total_clips_for_word} total).`,
        });
      } else if (result.saved_count > 0) {
        setUploadFeedback({
          type: 'warning',
          message: `Saved ${result.saved_count} clip(s) for "${result.word}" (${result.total_clips_for_word} total). Skipped: ${result.failed_files.join(', ')}.`,
        });
      } else {
        setUploadFeedback({
          type: 'error',
          message: `No clips saved. ${result.failed_files.join(', ') || 'Make sure your hands are clearly visible.'}`,
        });
      }
    } catch (err) {
      setUploadFeedback({
        type: 'error',
        message: err instanceof Error ? err.message : 'Video upload failed.',
      });
    } finally {
      setIsUploadingVideos(false);
      setUploadStatusText(null);
      if (videoInputRef.current) {
        videoInputRef.current.value = '';
      }
    }
  };

  const handleDropVideos = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingVideos(false);
    if (isUploadingVideos || isTraining || recPhase !== 'idle' || !backendReachable) {
      return;
    }
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      void handleVideoFilesUpload(e.dataTransfer.files);
    }
  };

  const handleTrainBiGRU = async () => {
    setIsTraining(true);
    setTrainResult(null);
    try {
      const res = await retrainLocalWordModel();
      onModelTrained();
      setTrainResult({
        type: 'success',
        message: `Trained ${res.num_classes} words (${res.total_clips} clips) · Validation Accuracy: ${Math.round(
          res.val_accuracy * 100
        )}%! Ready to test live.`,
      });
    } catch (err) {
      setTrainResult({
        type: 'error',
        message: err instanceof Error ? err.message : 'Training failed.',
      });
    } finally {
      setIsTraining(false);
    }
  };

  const handleDeleteWord = async (word: string) => {
    const updated = await deleteRecordedWord(word);
    if (updated) setDataset(updated);
  };

  const handleClearAllRecorded = async () => {
    const updated = await clearRecordedWords();
    if (updated) setDataset(updated);
    setTrainResult(null);
  };

  // --- Quick KNN Capture ---
  const startKnnCapture = () => {
    const clean = knnPhrase.trim();
    if (!clean || !isCameraActive) return;

    setKnnFeedback(null);
    knnSamplesRef.current = [];
    setKnnCapturedCount(0);
    setIsCapturingKnn(true);
    let missedTicks = 0;

    knnIntervalRef.current = window.setInterval(() => {
      const lm = latestLandmarksRef.current;
      if (lm && lm.length === 21) {
        missedTicks = 0;
        knnSamplesRef.current.push(normalizeLandmarks(lm));
        const count = knnSamplesRef.current.length;
        setKnnCapturedCount(count);

        if (count >= TARGET_KNN_SAMPLES) {
          stopKnnCapture();
          const newSign = createCustomSign(clean, [...knnSamplesRef.current]);
          onAddCustomSign(newSign);
          setKnnPhrase('');
          setKnnCapturedCount(0);
          knnSamplesRef.current = [];
          setKnnFeedback({
            type: 'success',
            message: `Saved "${clean}" (${TARGET_KNN_SAMPLES} samples). Test it in Quick Signs mode!`,
          });
          onPreviewSpeak(clean);
        }
      } else {
        missedTicks += 1;
        if (missedTicks > 50) {
          stopKnnCapture();
          setKnnFeedback({
            type: 'warning',
            message: 'Hand left the frame. Keep your hand visible during capture.',
          });
        }
      }
    }, KNN_INTERVAL_MS);
  };

  const recordedEntries = Object.entries(dataset.words);
  const currentWordCount = dataset.words[wordName.trim().toLowerCase()] ?? 0;

  return (
    <section
      aria-label="Personal Sign Training Studio"
      className="studio-card flex h-full flex-col rounded-2xl sm:rounded-3xl p-4 sm:p-5"
    >
      {/* Header + Sub-mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-indigo-400/15 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-fuchsia-500 to-pink-500 text-white shadow-md shadow-pink-500/30">
            {subMode === 'bigru' ? (
              <Brain className="h-5 w-5" />
            ) : (
              <Sparkles className="h-5 w-5" />
            )}
          </div>
          <div>
            <h2 className="text-base sm:text-lg font-extrabold tracking-tight text-white">
              Teach Your Own Signs
            </h2>
            <p className="text-xs text-indigo-200/75">
              {subMode === 'bigru'
                ? 'Record or upload clips to train your personal model'
                : 'Instant 2s static pose trainer for Quick Signs'}
            </p>
          </div>
        </div>

        <div className="inline-flex gap-1 rounded-xl border border-indigo-300/15 bg-[#0a0f24]/90 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubMode('bigru')}
            className={`rounded-lg px-2.5 py-1 font-bold transition cursor-pointer ${
              subMode === 'bigru'
                ? 'bg-gradient-to-r from-fuchsia-500 to-pink-500 text-white'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            Word Model
          </button>
          <button
            type="button"
            onClick={() => setSubMode('knn')}
            className={`rounded-lg px-2.5 py-1 font-bold transition cursor-pointer ${
              subMode === 'knn'
                ? 'bg-gradient-to-r from-amber-400 to-pink-400 text-slate-950'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            Quick Pose
          </button>
        </div>
      </div>

      {/* Camera Readiness */}
      {!isCameraActive && (
        <div className="mt-4 flex items-center justify-between gap-3 rounded-2xl border border-amber-500/35 bg-amber-950/30 px-4 py-3">
          <div className="flex items-center gap-2 text-xs sm:text-sm font-medium text-amber-200">
            <Hand className="h-4 w-4 text-amber-400" />
            <span>Start your webcam to begin recording signs</span>
          </div>
          <button
            type="button"
            onClick={onRequestStartCamera}
            className="rounded-xl bg-cyan-400 px-3.5 py-1.5 text-xs font-extrabold text-slate-950 hover:bg-cyan-300 cursor-pointer"
          >
            Start Camera
          </button>
        </div>
      )}

      {subMode === 'bigru' ? (
        <div className="mt-4 flex flex-1 flex-col justify-between gap-4">
          <div className="space-y-3.5">
            {/* Step 1: Pick or Type Word */}
            <div>
              <div className="flex items-center justify-between">
                <label
                  htmlFor="bigru-word-input"
                  className="text-[11px] font-bold uppercase tracking-wider text-slate-400"
                >
                  1. Pick or Type a Word (Aim for 8–10 clips each)
                </label>
                <span className="font-mono text-xs font-bold text-cyan-300">
                  {currentWordCount} clips saved
                </span>
              </div>
              <input
                id="bigru-word-input"
                type="text"
                value={wordName}
                onChange={(e) => setWordName(e.target.value)}
                disabled={recPhase !== 'idle' || isTraining}
                placeholder="e.g., hello, hospital, peace..."
                className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-base sm:text-sm font-bold text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none disabled:opacity-60"
              />

              <div className="mt-2 flex flex-wrap gap-1.5">
                {STARTER_SENTENCE_WORDS.map((w) => {
                  const count = dataset.words[w] ?? 0;
                  const active = wordName.trim().toLowerCase() === w;
                  return (
                    <button
                      key={w}
                      type="button"
                      disabled={recPhase !== 'idle' || isTraining}
                      onClick={() => setWordName(w)}
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs font-semibold transition cursor-pointer ${
                        active
                          ? 'border-cyan-400 bg-cyan-500/20 text-white'
                          : count >= 5
                            ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-200'
                            : count > 0
                              ? 'border-slate-700 bg-slate-900 text-slate-200'
                              : 'border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      <span>{w}</span>
                      {count > 0 && (
                        <span className="rounded-full bg-slate-950/70 px-1.5 font-mono text-[10px]">
                          {count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Step 2: Record 1 Clip or Auto-Record 5 Clips */}
            <div>
              <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                2. Record Clips of "{wordName.trim() || '...'}"
              </div>
              {recPhase !== 'idle' ? (
                <div className="rounded-2xl border border-rose-500/50 bg-rose-950/40 p-4">
                  <div className="flex items-center justify-between text-sm font-extrabold">
                    <span className="inline-flex items-center gap-2 text-rose-200">
                      <CircleDot className="h-4 w-4 animate-ping text-rose-400" />
                      {recPhase === 'countdown'
                        ? `Get ready... ${countdownNum}`
                        : `SIGN "${wordName.trim().toUpperCase()}" NOW!`}
                    </span>
                    <span className="font-mono text-xs text-rose-200">
                      Clip {burstProgress?.current}/{burstProgress?.total} ·{' '}
                      {clipFrameCount}/{WORD_SEQ_LEN}
                    </span>
                  </div>
                  <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-900">
                    <div
                      className={`h-full rounded-full transition-all duration-75 ${
                        recPhase === 'countdown'
                          ? 'bg-amber-400'
                          : 'bg-gradient-to-r from-rose-500 to-cyan-400'
                      }`}
                      style={{
                        width:
                          recPhase === 'countdown'
                            ? '15%'
                            : `${Math.round((clipFrameCount / WORD_SEQ_LEN) * 100)}%`,
                      }}
                    />
                  </div>
                  <div className="mt-2.5 flex justify-end">
                    <button
                      type="button"
                      onClick={handleStopRecording}
                      className="text-xs font-bold text-rose-300 hover:text-white cursor-pointer"
                    >
                      Stop Recording
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-2.5">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => void recordBurst(1)}
                      disabled={
                        !isCameraActive ||
                        !wordName.trim() ||
                        isTraining ||
                        isUploadingVideos ||
                        !backendReachable
                      }
                      className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3 py-3 text-xs sm:text-sm font-bold text-white transition hover:border-cyan-400/60 hover:bg-slate-900 disabled:opacity-40 cursor-pointer"
                    >
                      <CircleDot className="h-4 w-4 text-rose-400" />
                      Record 1 Clip (2s)
                    </button>
                    <button
                      type="button"
                      onClick={() => void recordBurst(5)}
                      disabled={
                        !isCameraActive ||
                        !wordName.trim() ||
                        isTraining ||
                        isUploadingVideos ||
                        !backendReachable
                      }
                      className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-3 py-3 text-xs sm:text-sm font-extrabold text-slate-950 shadow-md shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-40 cursor-pointer"
                    >
                      <Play className="h-4 w-4 fill-slate-950" />
                      Auto-Record 5 Clips
                    </button>
                  </div>

                  {/* Upload Pre-Recorded Sign Videos (MP4/MOV/WEBM) */}
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      if (!isUploadingVideos && !isTraining && backendReachable) {
                        setIsDraggingVideos(true);
                      }
                    }}
                    onDragLeave={() => setIsDraggingVideos(false)}
                    onDrop={handleDropVideos}
                    className={`rounded-2xl border border-dashed p-3 transition ${
                      isDraggingVideos
                        ? 'border-cyan-400 bg-cyan-950/35'
                        : 'border-slate-700/90 bg-slate-950/60 hover:border-slate-600'
                    }`}
                  >
                    <input
                      ref={videoInputRef}
                      type="file"
                      accept=".mp4,.mov,.webm,video/mp4,video/quicktime,video/webm"
                      multiple
                      disabled={
                        !wordName.trim() ||
                        isTraining ||
                        isUploadingVideos ||
                        !backendReachable
                      }
                      onChange={(e) => {
                        if (e.target.files && e.target.files.length > 0) {
                          void handleVideoFilesUpload(e.target.files);
                        }
                      }}
                      className="hidden"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs text-slate-300">
                        <FileVideo className="h-4 w-4 shrink-0 text-cyan-400" />
                        <span>
                          {isUploadingVideos && uploadStatusText
                            ? uploadStatusText
                            : 'Or drop / upload your own clips (.mp4, .mov, .webm)'}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => videoInputRef.current?.click()}
                        disabled={
                          !wordName.trim() ||
                          isTraining ||
                          isUploadingVideos ||
                          !backendReachable
                        }
                        className="inline-flex w-full sm:w-auto items-center justify-center gap-1.5 rounded-xl border border-cyan-400/40 bg-cyan-500/15 px-3 py-2 sm:py-1.5 text-xs font-bold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-40 cursor-pointer"
                      >
                        {isUploadingVideos ? (
                          <>
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            Uploading...
                          </>
                        ) : (
                          <>
                            <Upload className="h-3.5 w-3.5" />
                            Upload Videos (MP4/MOV/WEBM)
                          </>
                        )}
                      </button>
                    </div>

                    {isUploadingVideos && (
                      <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div className="h-full w-2/3 animate-pulse rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400" />
                      </div>
                    )}

                    {uploadFeedback && (
                      <p
                        className={`mt-2 text-xs font-medium ${
                          uploadFeedback.type === 'success'
                            ? 'text-emerald-300'
                            : uploadFeedback.type === 'warning'
                              ? 'text-amber-300'
                              : 'text-rose-300'
                        }`}
                      >
                        {uploadFeedback.message}
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Recorded Words Summary */}
            <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-3.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                  Recorded Dataset ({dataset.total_clips} clips)
                </span>
                {recordedEntries.length > 0 && (
                  <button
                    type="button"
                    onClick={() => void handleClearAllRecorded()}
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-rose-400 hover:text-rose-300 cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Reset All
                  </button>
                )}
              </div>

              {recordedEntries.length === 0 ? (
                <p className="mt-2 text-xs text-slate-500">
                  Record at least 2 words (5–10 clips each), then click Train below!
                </p>
              ) : (
                <div className="mt-2.5 flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                  {recordedEntries.map(([w, count]) => (
                    <span
                      key={w}
                      className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-semibold text-slate-100"
                    >
                      <span>{w}</span>
                      <span className="font-mono text-[10px] text-emerald-300">
                        {count}
                      </span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteWord(w)}
                        aria-label={`Delete ${w}`}
                        className="text-slate-500 hover:text-rose-400 cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {trainResult && (
              <div
                className={`flex items-start justify-between gap-2 rounded-2xl border px-3.5 py-2.5 text-xs sm:text-sm ${
                  trainResult.type === 'success'
                    ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-200'
                    : 'border-rose-500/40 bg-rose-950/40 text-rose-200'
                }`}
              >
                <div className="flex items-start gap-2">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{trainResult.message}</span>
                </div>
                {trainResult.type === 'success' && (
                  <button
                    type="button"
                    onClick={() => onGoToTranslate('isl-words')}
                    className="shrink-0 rounded-lg bg-emerald-400 px-2.5 py-1 text-xs font-extrabold text-slate-950 hover:bg-emerald-300 cursor-pointer"
                  >
                    Test Live →
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Step 3: One-Click Local BiGRU Train Button */}
          <button
            type="button"
            onClick={() => void handleTrainBiGRU()}
            disabled={!dataset.can_train || isTraining || isUploadingVideos || recPhase !== 'idle'}
            className="flex w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-fuchsia-500 via-cyan-400 to-emerald-400 px-5 py-3.5 text-sm font-extrabold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
          >
            {isTraining ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Training Personal BiGRU (~20s)...
              </>
            ) : (
              <>
                <Brain className="h-4 w-4" />
                3. Train Personal BiGRU Model Now
              </>
            )}
          </button>
        </div>
      ) : (
        /* --- Quick Static KNN Sub-mode --- */
        <div className="mt-4 flex flex-1 flex-col justify-between gap-4">
          <div className="space-y-4">
            <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/75 px-3.5 py-2 text-xs">
              <Hand
                className={`h-4 w-4 ${
                  !isCameraActive
                    ? 'text-slate-500'
                    : handVisible
                      ? 'text-emerald-400'
                      : 'text-amber-400'
                }`}
              />
              <span className="text-slate-300">
                {!isCameraActive
                  ? 'Camera standby'
                  : handVisible
                    ? 'Hand detected — hold pose steady'
                    : 'Show one hand to the camera'}
              </span>
            </div>

            <div>
              <label
                htmlFor="knn-phrase-input"
                className="text-[11px] font-bold uppercase tracking-wider text-slate-400"
              >
                Static Sign Phrase (Quick Signs Mode)
              </label>
              <input
                id="knn-phrase-input"
                type="text"
                value={knnPhrase}
                onChange={(e) => setKnnPhrase(e.target.value)}
                disabled={isCapturingKnn}
                placeholder='e.g., "Welcome Judges"'
                className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-base sm:text-sm font-bold text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
              <div className="mt-2 flex flex-wrap gap-1.5">
                {QUICK_KNN_PHRASES.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => setKnnPhrase(p)}
                    className="rounded-full border border-slate-800 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:border-fuchsia-400/50 cursor-pointer"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            {isCapturingKnn ? (
              <div className="rounded-xl border border-cyan-500/40 bg-cyan-950/35 p-3.5">
                <div className="flex justify-between text-xs font-bold text-cyan-200">
                  <span>Capturing pose...</span>
                  <span className="font-mono">
                    {knnCapturedCount} / {TARGET_KNN_SAMPLES}
                  </span>
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                    style={{
                      width: `${Math.round((knnCapturedCount / TARGET_KNN_SAMPLES) * 100)}%`,
                    }}
                  />
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={startKnnCapture}
                disabled={!isCameraActive || !knnPhrase.trim()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-fuchsia-400 to-cyan-400 px-4 py-3 text-sm font-extrabold text-slate-950 disabled:opacity-40 cursor-pointer"
              >
                <Sparkles className="h-4 w-4" />
                Hold Pose &amp; Capture (2s)
              </button>
            )}

            {knnFeedback && (
              <div className="flex items-center justify-between gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-200">
                <span>{knnFeedback.message}</span>
                {knnFeedback.type === 'success' && (
                  <button
                    type="button"
                    onClick={() => onGoToTranslate('quick-signs')}
                    className="rounded-lg bg-emerald-400 px-2 py-1 font-bold text-slate-950 cursor-pointer"
                  >
                    Test →
                  </button>
                )}
              </div>
            )}

            <div className="border-t border-slate-800 pt-3">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-bold uppercase tracking-wider">
                  Saved Static Signs ({customSigns.length})
                </span>
                {customSigns.length > 0 && (
                  <button
                    type="button"
                    onClick={onResetCustomSigns}
                    className="text-rose-400 hover:text-rose-300 cursor-pointer"
                  >
                    Reset All
                  </button>
                )}
              </div>
              <ul className="mt-2 space-y-1.5 max-h-40 overflow-y-auto">
                {customSigns.map((sign) => (
                  <li
                    key={sign.id}
                    className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/75 px-3 py-2 text-xs"
                  >
                    <span className="font-bold text-white">✨ {sign.label}</span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => onPreviewSpeak(sign.label)}
                        className="p-1 text-slate-400 hover:text-cyan-300 cursor-pointer"
                      >
                        <Volume2 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteCustomSign(sign.id)}
                        className="p-1 text-slate-400 hover:text-rose-300 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
