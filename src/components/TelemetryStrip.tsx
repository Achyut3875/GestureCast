import {
  Activity,
  AlertTriangle,
  Brain,
  Globe,
  Hand,
  ScanFace,
  SunDim,
} from 'lucide-react';
import { type RecognitionMode, type TelemetryData } from './WebcamStage';
import { type BackendHealth } from '../utils/apiClassifier';
import {
  LANGUAGE_OPTIONS,
  type OutputLanguage,
} from '../utils/translations';

interface TelemetryStripProps {
  isCameraActive: boolean;
  telemetry: TelemetryData;
  language: OutputLanguage;
  onLanguageChange: (lang: OutputLanguage) => void;
  hasNativeVoice: boolean;
  backendHealth: BackendHealth;
  recognitionMode: RecognitionMode;
  onRecognitionModeChange: (mode: RecognitionMode) => void;
}

export function TelemetryStrip({
  isCameraActive,
  telemetry,
  language,
  onLanguageChange,
  hasNativeVoice,
  backendHealth,
  recognitionMode,
  onRecognitionModeChange,
}: TelemetryStripProps) {
  const { fps, handConfidence, faceCue, lighting } = telemetry;

  const isBackendOnline = backendHealth.status === 'connected';
  const isBackendConnecting = backendHealth.status === 'connecting';

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/75 bg-slate-900/65 px-4 py-2.5 backdrop-blur-xl">
      {/* Left: Prominent Engine Switcher */}
      <div className="flex flex-wrap items-center gap-3">
        <div
          role="group"
          aria-label="Recognition engine"
          className="inline-flex items-center rounded-xl border border-slate-800 bg-slate-950/90 p-1 text-xs"
        >
          <button
            type="button"
            onClick={() => onRecognitionModeChange('isl-words')}
            aria-pressed={recognitionMode === 'isl-words'}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-bold transition cursor-pointer ${
              recognitionMode === 'isl-words'
                ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Brain className="h-3.5 w-3.5" />
            <span>
              ISL BiGRU {backendHealth.numClasses > 0 ? `(${backendHealth.numClasses})` : ''}
            </span>
          </button>
          <button
            type="button"
            onClick={() => onRecognitionModeChange('quick-signs')}
            aria-pressed={recognitionMode === 'quick-signs'}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-bold transition cursor-pointer ${
              recognitionMode === 'quick-signs'
                ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Hand className="h-3.5 w-3.5" />
            <span>Quick Signs (10)</span>
          </button>
        </div>

        {/* Subtle Backend Status Indicator */}
        <div
          title={
            isBackendOnline
              ? `FastAPI BiGRU ready (${backendHealth.numClasses} ISL words)`
              : isBackendConnecting
                ? 'Connecting to FastAPI ML server...'
                : 'FastAPI backend offline — local Quick Signs active'
          }
          className="hidden sm:inline-flex items-center gap-2 text-xs font-medium text-slate-400"
        >
          <span
            className={`h-2 w-2 rounded-full ${
              isBackendOnline
                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                : isBackendConnecting
                  ? 'bg-cyan-400 animate-pulse'
                  : 'bg-slate-600'
            }`}
          />
          <span
            className={
              isBackendOnline
                ? 'text-emerald-300'
                : isBackendConnecting
                  ? 'text-cyan-300'
                  : 'text-slate-500'
            }
          >
            {isBackendOnline
              ? 'ML Server Connected'
              : isBackendConnecting
                ? 'Connecting...'
                : 'Local Fallback'}
          </span>
        </div>
      </div>

      {/* Right: Compact Live Telemetry & Output Language */}
      <div className="flex flex-wrap items-center gap-2.5 text-xs">
        {isCameraActive && (
          <>
            <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-950/75 px-2.5 py-1 font-mono text-slate-300 border border-slate-800/80">
              <Activity
                className={`h-3.5 w-3.5 ${
                  fps >= 20 ? 'text-emerald-400' : 'text-amber-400'
                }`}
              />
              <span>{fps} FPS</span>
              {handConfidence !== null && (
                <span className="text-cyan-300">· {handConfidence}%</span>
              )}
            </span>

            {faceCue.expression !== 'neutral' && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-semibold ${
                  faceCue.expression === 'question'
                    ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                    : 'border-rose-400/40 bg-rose-500/15 text-rose-200'
                }`}
              >
                <ScanFace className="h-3.5 w-3.5" />
                <span>{faceCue.label}</span>
              </span>
            )}

            {lighting !== 'good' && (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-950/60 px-2.5 py-1 font-semibold text-amber-200">
                {lighting === 'low-light' ? (
                  <>
                    <SunDim className="h-3.5 w-3.5 text-amber-400" />
                    Low Light
                  </>
                ) : (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                    Low Contrast
                  </>
                )}
              </span>
            )}
          </>
        )}

        <label
          title={
            !hasNativeVoice && language !== 'en'
              ? 'Using phonetic fallback voice for this language'
              : 'Select spoken & caption language'
          }
          className="inline-flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/90 px-3 py-1.5 text-xs font-semibold text-slate-200"
        >
          <Globe className="h-3.5 w-3.5 text-cyan-400" />
          <select
            value={language}
            onChange={(e) => onLanguageChange(e.target.value as OutputLanguage)}
            aria-label="Output language"
            className="bg-transparent font-bold text-cyan-200 focus:outline-none cursor-pointer"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option
                key={opt.code}
                value={opt.code}
                className="bg-slate-900 text-slate-100"
              >
                {opt.name} ({opt.nativeName})
              </option>
            ))}
          </select>
        </label>
      </div>
    </div>
  );
}
