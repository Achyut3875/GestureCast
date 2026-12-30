import { useState } from 'react';
import {
  Activity,
  Brain,
  CheckCircle2,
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

const DEMO_SEQUENCES: Array<{ label: string; words: string[] }> = [
  { label: 'Hospital', words: ['hello', 'i', 'sick', 'hospital'] },
  { label: 'Doctor', words: ['goodmorning', 'i', 'sick', 'medicine'] },
  { label: 'Student', words: ['hello', 'i', 'student', 'university'] },
  { label: 'Greeting', words: ['goodmorning', 'howareyou'] },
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

  const topConfidence = prediction?.confidence ?? 0;
  const topPct = Math.round(topConfidence * 100);
  const thresholdPct = Math.round(confidenceThreshold * 100);
  const passesGate = Boolean(prediction && topConfidence >= confidenceThreshold);
  const bufferPct = Math.min(100, Math.round((bufferSize / WORD_SEQ_LEN) * 100));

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
      className="flex h-full flex-col justify-between gap-4 rounded-3xl border border-slate-800/80 bg-slate-900/75 p-5 shadow-2xl shadow-black/50 backdrop-blur-2xl"
    >
      <div className="space-y-4">
        {/* Header */}
        <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 pb-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-emerald-400/30 bg-emerald-500/10 text-emerald-300">
              <Brain className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-sm sm:text-base font-extrabold tracking-tight text-white">
                ISL BiGRU ({vocabulary.length > 0 ? vocabulary.length : 34} Words)
              </h2>
              <p className="text-[11px] text-slate-400">
                Keep both shoulders visible for best accuracy
              </p>
            </div>
          </div>

          <span
            className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-bold tracking-wide ${
              backendModelLoaded
                ? 'border-emerald-500/40 bg-emerald-950/50 text-emerald-300'
                : backendConnecting
                  ? 'border-cyan-500/40 bg-cyan-950/50 text-cyan-300 animate-pulse'
                  : 'border-amber-500/40 bg-amber-950/50 text-amber-300'
            }`}
          >
            {backendModelLoaded
              ? '97.6% VAL'
              : backendConnecting
                ? 'WAKING...'
                : 'OFFLINE'}
          </span>
        </div>

        {/* Primary 2-Second Segmented Capture CTA */}
        <button
          type="button"
          onClick={onTriggerCaptureWord}
          disabled={!isCameraActive || !backendModelLoaded || isCapturingWord}
          className={`relative flex w-full items-center justify-center gap-2 overflow-hidden rounded-2xl px-4 py-3.5 text-sm font-extrabold transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 ${
            isCapturingWord
              ? 'border border-rose-400/60 bg-rose-950/60 text-rose-100'
              : 'bg-gradient-to-r from-cyan-400 to-emerald-400 text-slate-950 shadow-lg shadow-cyan-500/20 hover:brightness-110 active:scale-[0.99]'
          }`}
        >
          {isCapturingWord && (
            <span
              className="pointer-events-none absolute inset-y-0 left-0 bg-rose-500/35 transition-all duration-100"
              style={{ width: `${Math.round(captureProgress * 100)}%` }}
            />
          )}
          <CircleDot
            className={`relative h-4 w-4 ${isCapturingWord ? 'animate-ping text-rose-400' : ''}`}
          />
          <span className="relative">
            {isCapturingWord
              ? `Signing... (${Math.round(captureProgress * 100)}%)`
              : 'Capture 1 ISL Word (2s) · Space'}
          </span>
        </button>

        {/* Current Prediction Card */}
        <div className="rounded-2xl border border-slate-800/90 bg-slate-950/80 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Live Prediction
            </span>
            {passesGate ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-300">
                <CheckCircle2 className="h-3 w-3" />
                Accepted
              </span>
            ) : (
              <span className="font-mono text-[11px] text-slate-500">
                <Activity className="mr-1 inline h-3 w-3 text-cyan-400" />
                {bufferSize}/{WORD_SEQ_LEN} frames
              </span>
            )}
          </div>

          <div className="mt-1.5 flex items-baseline justify-between gap-2">
            <div
              className={`truncate text-2xl sm:text-3xl font-extrabold tracking-tight ${
                prediction
                  ? passesGate
                    ? 'text-emerald-300'
                    : 'text-white'
                  : 'text-slate-600'
              }`}
            >
              {prediction ? prediction.word : 'Ready'}
            </div>
            <div className="font-mono text-xl font-extrabold text-cyan-300">
              {prediction ? `${topPct}%` : '--'}
            </div>
          </div>

          {/* Confidence Bar with Gate Marker */}
          <div className="relative mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-150 ${
                passesGate
                  ? 'bg-gradient-to-r from-emerald-400 to-cyan-400'
                  : 'bg-gradient-to-r from-slate-500 to-cyan-500/70'
              }`}
              style={{ width: `${topPct}%` }}
            />
            <div
              title={`Confidence Gate: ${thresholdPct}%`}
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-amber-300 shadow-[0_0_6px_#fcd34d]"
              style={{ left: `${thresholdPct}%` }}
            />
          </div>

          {/* Thin buffer bar + hands state */}
          <div className="mt-2.5 flex items-center justify-between text-[11px]">
            <span
              className={
                !isCameraActive
                  ? 'text-slate-500'
                  : handsVisible
                    ? 'font-medium text-emerald-300'
                    : 'text-slate-500'
              }
            >
              {!isCameraActive
                ? 'Start camera or test sentences below'
                : handsVisible
                  ? `Buffer ${bufferPct}% · streaming`
                  : 'Hands down'}
            </span>
            {autoTranslateRemainingMs !== null && (
              <span className="inline-flex items-center gap-1 font-mono font-bold text-amber-300 animate-pulse">
                <Clock className="h-3 w-3" />
                {(autoTranslateRemainingMs / 1000).toFixed(1)}s
              </span>
            )}
          </div>

          {/* Top 3 Candidates */}
          {prediction && prediction.top_k.length > 0 && (
            <div className="mt-3.5 space-y-1.5 border-t border-slate-800/80 pt-3">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                Top 3 (click any to add)
              </div>
              {prediction.top_k.slice(0, 3).map((item, idx) => {
                const pct = Math.round(item.confidence * 100);
                return (
                  <button
                    key={`${item.word}-${idx}`}
                    type="button"
                    onClick={() => onManualAddGloss(item.word)}
                    className="group flex w-full items-center gap-2 rounded-lg bg-slate-900/80 px-2.5 py-1.5 text-left transition hover:bg-slate-800 cursor-pointer"
                  >
                    <span className="font-mono text-[10px] font-bold text-slate-500 w-4">
                      #{idx + 1}
                    </span>
                    <span className="flex-1 truncate text-xs font-bold text-slate-200 group-hover:text-cyan-200">
                      {item.word}
                    </span>
                    <span className="font-mono text-[11px] font-semibold text-slate-400">
                      {pct}%
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Confidence Gate Slider */}
        <div className="rounded-2xl border border-slate-800/80 bg-slate-950/60 px-3.5 py-2.5">
          <label className="flex items-center justify-between text-xs font-semibold text-slate-300">
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-amber-400" />
              Confidence Gate
            </span>
            <span className="font-mono font-bold text-amber-300">
              {thresholdPct}%
            </span>
          </label>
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
            className="mt-1.5 w-full accent-amber-400 cursor-pointer"
          />
        </div>
      </div>

      {/* Test Sentences & Manual Word Input */}
      <div className="space-y-2.5 border-t border-slate-800/80 pt-3.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500 mr-0.5">
            <Sparkles className="h-3 w-3 text-cyan-400" />
            Try Sentence:
          </span>
          {DEMO_SEQUENCES.map((demo) => (
            <button
              key={demo.label}
              type="button"
              onClick={() => onLoadDemoGlosses(demo.words)}
              className="rounded-full border border-slate-800 bg-slate-950 px-2.5 py-1 text-[11px] font-semibold text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-200 cursor-pointer"
            >
              {demo.label}
            </button>
          ))}
        </div>

        <form onSubmit={handleManualSubmit} className="flex items-center gap-2">
          <input
            type="text"
            list="isl-word-vocabulary"
            value={manualWord}
            onChange={(e) => setManualWord(e.target.value)}
            placeholder="Add any word manually..."
            className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs sm:text-sm font-medium text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
          <datalist id="isl-word-vocabulary">
            {vocabulary.map((w) => (
              <option key={w} value={w} />
            ))}
          </datalist>
          <button
            type="submit"
            disabled={!manualWord.trim()}
            className="inline-flex items-center gap-1 rounded-xl bg-slate-800 px-3 py-2 text-xs font-bold text-cyan-200 border border-slate-700 transition hover:border-cyan-400/60 hover:bg-slate-700 disabled:opacity-35 cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
            Add
          </button>
        </form>
      </div>
    </aside>
  );
}
