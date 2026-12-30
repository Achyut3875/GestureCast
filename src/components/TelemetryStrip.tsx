import {
  Activity,
  AlertOctagon,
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
  onOpenEmergency: () => void;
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
  onOpenEmergency,
}: TelemetryStripProps) {
  const { fps, handConfidence, faceCue, lighting } = telemetry;

  const isBackendOnline = backendHealth.status === 'connected';
  const isBackendConnecting = backendHealth.status === 'connecting';

  return (
    <div className="studio-card flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between rounded-2xl px-3.5 py-2.5 sm:px-4">
      {/* Left: Vibrant Mode Toggle + Clean Status Pill */}
      <div className="flex flex-wrap items-center justify-between sm:justify-start gap-2 sm:gap-3">
        <div
          role="group"
          aria-label="Recognition engine"
          className="grid flex-1 sm:flex-none grid-cols-2 sm:inline-flex items-center gap-1 rounded-xl border border-indigo-300/15 bg-[#0a0f24]/90 p-1 text-xs"
        >
          <button
            type="button"
            onClick={() => onRecognitionModeChange('isl-words')}
            aria-pressed={recognitionMode === 'isl-words'}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 sm:px-3 py-1.5 font-bold transition cursor-pointer ${
              recognitionMode === 'isl-words'
                ? 'bg-gradient-to-r from-violet-500 to-fuchsia-500 text-white shadow-sm shadow-violet-500/30'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Brain className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">
              ISL Words {backendHealth.numClasses > 0 ? `(${backendHealth.numClasses})` : ''}
            </span>
          </button>
          <button
            type="button"
            onClick={() => onRecognitionModeChange('quick-signs')}
            aria-pressed={recognitionMode === 'quick-signs'}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 sm:px-3 py-1.5 font-bold transition cursor-pointer ${
              recognitionMode === 'quick-signs'
                ? 'bg-gradient-to-r from-amber-400 to-pink-400 text-slate-950 shadow-sm shadow-amber-500/30'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Hand className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">Quick Signs</span>
          </button>
        </div>

        <div
          title={
            isBackendOnline
              ? `ML server ready (${backendHealth.numClasses} ISL words)`
              : isBackendConnecting
                ? 'Connecting to ML server...'
                : 'ML server offline — Quick Signs active'
          }
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 sm:px-3 py-1 text-[11px] sm:text-xs font-semibold ${
            isBackendOnline
              ? 'border-emerald-400/35 bg-emerald-500/15 text-emerald-200'
              : isBackendConnecting
                ? 'border-sky-400/35 bg-sky-500/15 text-sky-200'
                : 'border-amber-400/30 bg-amber-500/10 text-amber-200'
          }`}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              isBackendOnline
                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                : isBackendConnecting
                  ? 'bg-sky-400 animate-pulse'
                  : 'bg-amber-400'
            }`}
          />
          <span>
            {isBackendOnline
              ? 'AI Ready'
              : isBackendConnecting
                ? 'Waking...'
                : 'Offline'}
          </span>
        </div>
      </div>

      {/* Right: Live Cues (only while camera runs) + Language Selector + SOS */}
      <div className="flex flex-wrap items-center justify-between sm:justify-end gap-2 text-xs">
        {isCameraActive && (
          <>
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-400/25 bg-cyan-500/10 px-2.5 py-1.5 font-mono text-cyan-100">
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
                className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 font-bold ${
                  faceCue.expression === 'question'
                    ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
                    : 'border-rose-400/45 bg-rose-500/15 text-rose-200'
                }`}
              >
                <ScanFace className="h-3.5 w-3.5" />
                <span>{faceCue.label}</span>
              </span>
            )}

            {lighting !== 'good' && (
              <span className="inline-flex items-center gap-1.5 rounded-xl border border-amber-400/45 bg-amber-500/15 px-2.5 py-1.5 font-bold text-amber-100">
                {lighting === 'low-light' ? (
                  <>
                    <SunDim className="h-3.5 w-3.5 text-amber-300" />
                    Low Light
                  </>
                ) : (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-300" />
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
          className="inline-flex items-center gap-2 rounded-xl border border-violet-400/35 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-100"
        >
          <Globe className="h-3.5 w-3.5 text-violet-300" />
          <select
            value={language}
            onChange={(e) => onLanguageChange(e.target.value as OutputLanguage)}
            aria-label="Output language"
            className="bg-transparent font-bold text-white focus:outline-none cursor-pointer"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option
                key={opt.code}
                value={opt.code}
                className="bg-[#101633] text-slate-100"
              >
                {opt.name} ({opt.nativeName})
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          onClick={onOpenEmergency}
          title="Open Emergency Quick Alerts & Contacts"
          className="inline-flex items-center gap-1.5 rounded-xl border border-rose-400/60 bg-gradient-to-r from-rose-600 to-red-600 px-3 py-1.5 text-xs font-extrabold text-white shadow-md shadow-rose-600/30 transition hover:brightness-110 active:scale-[0.98] cursor-pointer"
        >
          <AlertOctagon className="h-3.5 w-3.5" />
          <span>SOS</span>
        </button>
      </div>
    </div>
  );
}
