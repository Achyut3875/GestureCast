import { useState } from 'react';
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CircleDot,
  Clock,
  Plus,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import {
  WORD_SEQ_LEN,
  type WordPredictionResult,
} from '../utils/apiClassifier';

interface WordPredictionPanelProps {
  backendModelLoaded: boolean;
  backendConnecting?: boolean;
  isCameraActive: boolean;
  handsVisible: boolean;
  bufferSize: number;
  prediction: WordPredictionResult | null;
  confidenceThreshold: number;
  onConfidenceThresholdChange: (val: number) => void;
  autoTranslateRemainingMs: number | null;
  isCapturingWord: boolean;
  captureProgress: number;
  onTriggerCaptureWord: () => void;
  vocabulary: string[];
  onManualAddGloss: (word: string) => void;
  onLoadDemoGlosses: (words: string[]) => void;
}

const DEMO_SEQUENCES: Array<{
  label: string;
  emoji: string;
  words: string[];
  chipClass: string;
}> = [
  {
    label: 'Hospital',
    emoji: '🏥',
    words: ['hello', 'i', 'sick', 'hospital'],
    chipClass:
      'border-rose-400/40 bg-rose-500/15 text-rose-100 hover:bg-rose-500/25',
  },
  {
    label: 'Doctor',
    emoji: '💊',
    words: ['goodmorning', 'i', 'sick', 'medicine'],
    chipClass:
      'border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25',
  },
  {
    label: 'Student',
    emoji: '🎓',
    words: ['hello', 'i', 'student', 'university'],
    chipClass:
      'border-violet-400/40 bg-violet-500/15 text-violet-100 hover:bg-violet-500/25',
  },
  {
    label: 'Greeting',
    emoji: '👋',
    words: ['goodmorning', 'howareyou'],
    chipClass:
      'border-amber-400/40 bg-amber-500/15 text-amber-100 hover:bg-amber-500/25',
  },
];

export function WordPredictionPanel({
  backendModelLoaded,
  backendConnecting = false,
  isCameraActive,
  handsVisible,
  bufferSize,
  prediction,
  confidenceThreshold,
  onConfidenceThresholdChange,
  autoTranslateRemainingMs,
  isCapturingWord,
  captureProgress,
  onTriggerCaptureWord,
  vocabulary,
  onManualAddGloss,
  onLoadDemoGlosses,
}: WordPredictionPanelProps) {
  const [manualWord, setManualWord] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);

  const topConfidence = prediction?.confidence ?? 0;
  const topPct = Math.round(topConfidence * 100);
  const thresholdPct = Math.round(confidenceThreshold * 100);
  const passesGate = Boolean(prediction && topConfidence >= confidenceThreshold);

  const handleManualSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = manualWord.trim();
    if (!trimmed) return;
    onManualAddGloss(trimmed);
    setManualWord('');
  };

  return (
    <aside
      aria-label="Live ISL Word Prediction"
      className="studio-card flex h-full flex-col justify-between gap-4 rounded-2xl sm:rounded-3xl p-4 sm:p-5"
    >
      <div className="space-y-4">
        {/* Simple Vibrant Header */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-md shadow-violet-500/30">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-extrabold tracking-tight text-white">
                Word Recognition
              </h2>
              <p className="text-xs text-indigo-200/75">
                {vocabulary.length > 0 ? vocabulary.length : 34} ISL signs ready
              </p>
            </div>
          </div>

          <span
            className={`rounded-full border px-2.5 py-1 font-mono text-[10px] font-bold tracking-wide ${
              backendModelLoaded
                ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
                : backendConnecting
                  ? 'border-sky-400/45 bg-sky-500/15 text-sky-200 animate-pulse'
                  : 'border-amber-400/45 bg-amber-500/15 text-amber-200'
            }`}
          >
            {backendModelLoaded
              ? 'READY'
              : backendConnecting
                ? 'WAKING...'
                : 'OFFLINE'}
          </span>
        </div>

        {/* Big Friendly Capture Button */}
        <button
          type="button"
          onClick={onTriggerCaptureWord}
          disabled={!isCameraActive || !backendModelLoaded || isCapturingWord}
          className={`relative flex w-full items-center justify-center gap-2 overflow-hidden rounded-2xl px-4 py-3.5 text-sm font-extrabold transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-45 ${
            isCapturingWord
              ? 'border border-rose-400/70 bg-rose-500/25 text-white'
              : 'bg-brand-gradient text-slate-950 shadow-lg shadow-indigo-500/25 hover:brightness-110 active:scale-[0.99]'
          }`}
        >
          {isCapturingWord && (
            <span
              className="pointer-events-none absolute inset-y-0 left-0 bg-gradient-to-r from-rose-500/50 to-pink-400/50 transition-all duration-100"
              style={{ width: `${Math.round(captureProgress * 100)}%` }}
            />
          )}
          <CircleDot
            className={`relative h-4 w-4 ${isCapturingWord ? 'animate-ping text-rose-300' : ''}`}
          />
          <span className="relative">
            {isCapturingWord
              ? `Signing... ${Math.round(captureProgress * 100)}%`
              : 'Capture 1 Sign (2s) · Space'}
          </span>
        </button>

        {/* Clean Live Prediction Card */}
        <div className="rounded-2xl border border-indigo-300/15 bg-[#0a0f24]/85 p-4">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="font-bold uppercase tracking-wider text-indigo-300/75">
              Detected Sign
            </span>
            {passesGate ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-[11px] font-bold text-emerald-200">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                Added
              </span>
            ) : autoTranslateRemainingMs !== null ? (
              <span className="inline-flex items-center gap-1 font-mono font-bold text-amber-300 animate-pulse">
                <Clock className="h-3.5 w-3.5" />
                {(autoTranslateRemainingMs / 1000).toFixed(1)}s
              </span>
            ) : (
              <span className="font-mono text-[11px] text-indigo-200/60">
                {isCameraActive
                  ? handsVisible
                    ? `${bufferSize}/${WORD_SEQ_LEN} frames`
                    : 'Hands down'
                  : 'Standby'}
              </span>
            )}
          </div>

          <div className="mt-2 flex items-baseline justify-between gap-2">
            <div
              className={`truncate text-3xl font-extrabold tracking-tight ${
                prediction
                  ? passesGate
                    ? 'text-emerald-300'
                    : 'text-white'
                  : 'text-indigo-200/35'
              }`}
            >
              {prediction ? prediction.word : 'Ready'}
            </div>
            <div className="font-mono text-xl font-extrabold text-cyan-300">
              {prediction ? `${topPct}%` : '--'}
            </div>
          </div>

          {/* Vibrant Gradient Meter */}
          <div className="relative mt-3 h-2.5 w-full overflow-hidden rounded-full bg-indigo-950/90">
            <div
              className={`h-full rounded-full transition-all duration-150 ${
                passesGate
                  ? 'bg-gradient-to-r from-emerald-400 via-cyan-400 to-sky-400'
                  : 'bg-gradient-to-r from-violet-400 via-fuchsia-400 to-pink-400'
              }`}
              style={{ width: `${topPct}%` }}
            />
            <div
              title={`Threshold: ${thresholdPct}%`}
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-amber-300 shadow-[0_0_6px_#fcd34d]"
              style={{ left: `${thresholdPct}%` }}
            />
          </div>

          {/* Top 3 Candidates */}
          {prediction && prediction.top_k.length > 0 && (
            <div className="mt-3.5 space-y-1.5 border-t border-indigo-400/15 pt-3">
              {prediction.top_k.slice(0, 3).map((item, idx) => (
                <button
                  key={`${item.word}-${idx}`}
                  type="button"
                  onClick={() => onManualAddGloss(item.word)}
                  className="group flex w-full items-center gap-2 rounded-xl bg-white/[0.04] px-3 py-1.5 text-left transition hover:bg-violet-500/20 cursor-pointer"
                >
                  <span className="w-5 font-mono text-[11px] font-bold text-indigo-300/60">
                    #{idx + 1}
                  </span>
                  <span className="flex-1 truncate text-xs font-bold text-white group-hover:text-cyan-200">
                    {item.word}
                  </span>
                  <span className="font-mono text-xs font-semibold text-cyan-300/80">
                    {Math.round(item.confidence * 100)}%
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Colorful Quick Try Sentences */}
        <div className="space-y-2">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-indigo-200/75">
            <Sparkles className="h-3.5 w-3.5 text-amber-300" />
            Try a Sample Sentence
          </div>
          <div className="grid grid-cols-2 gap-2">
            {DEMO_SEQUENCES.map((demo) => (
              <button
                key={demo.label}
                type="button"
                onClick={() => onLoadDemoGlosses(demo.words)}
                className={`inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-bold transition cursor-pointer ${demo.chipClass}`}
              >
                <span aria-hidden="true">{demo.emoji}</span>
                <span>{demo.label}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Collapsible Advanced Drawer (keeps UI clean by default!) */}
      <div className="border-t border-indigo-400/15 pt-3">
        <button
          type="button"
          onClick={() => setShowAdvanced((prev) => !prev)}
          aria-expanded={showAdvanced}
          className="flex w-full items-center justify-between rounded-xl px-2 py-1.5 text-xs font-semibold text-indigo-200/75 transition hover:bg-white/5 hover:text-white cursor-pointer"
        >
          <span className="inline-flex items-center gap-1.5">
            <SlidersHorizontal className="h-3.5 w-3.5 text-pink-300" />
            Manual Word &amp; Sensitivity ({thresholdPct}%)
          </span>
          {showAdvanced ? (
            <ChevronUp className="h-4 w-4" />
          ) : (
            <ChevronDown className="h-4 w-4" />
          )}
        </button>

        {showAdvanced && (
          <div className="mt-2.5 space-y-3 rounded-2xl border border-indigo-300/15 bg-[#0a0f24]/80 p-3">
            <label className="block text-xs font-semibold text-slate-200">
              <div className="flex items-center justify-between">
                <span>Confidence Threshold</span>
                <span className="font-mono font-bold text-amber-300">
                  {thresholdPct}%
                </span>
              </div>
              <input
                type="range"
                min={0.25}
                max={0.9}
                step={0.05}
                value={confidenceThreshold}
                onChange={(e) =>
                  onConfidenceThresholdChange(parseFloat(e.target.value))
                }
                aria-label="Word confidence threshold"
                className="mt-1.5 w-full accent-pink-400 cursor-pointer"
              />
            </label>

            <form onSubmit={handleManualSubmit} className="flex items-center gap-2">
              <input
                type="text"
                list="isl-word-vocabulary"
                value={manualWord}
                onChange={(e) => setManualWord(e.target.value)}
                placeholder="Type any word..."
                className="min-w-0 flex-1 rounded-xl border border-indigo-400/25 bg-[#0e1530] px-3 py-2 text-base sm:text-xs font-medium text-white placeholder:text-slate-400 focus:border-cyan-400 focus:outline-none"
              />
              <datalist id="isl-word-vocabulary">
                {vocabulary.map((w) => (
                  <option key={w} value={w} />
                ))}
              </datalist>
              <button
                type="submit"
                disabled={!manualWord.trim()}
                className="inline-flex items-center gap-1 rounded-xl bg-gradient-to-r from-violet-500 to-cyan-500 px-3 py-2 text-xs font-bold text-white transition hover:brightness-110 disabled:opacity-35 cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                Add
              </button>
            </form>
          </div>
        )}
      </div>
    </aside>
  );
}
