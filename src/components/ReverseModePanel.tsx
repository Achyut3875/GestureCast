import {
  AlertTriangle,
  ArrowRightLeft,
  Globe,
  Mic,
  MicOff,
  Trash2,
} from 'lucide-react';
import { LANGUAGE_OPTIONS } from '../utils/translations';

interface ReverseModePanelProps {
  sttSupported: boolean;
  isListening: boolean;
  interimCaption: string;
  finalCaptions: string[];
  sttError: string | null;
  sttLocale: string;
  onSttLocaleChange: (locale: string) => void;
  onToggleListening: () => void;
  onClearCaptions: () => void;
}

export function ReverseModePanel({
  sttSupported,
  isListening,
  interimCaption,
  finalCaptions,
  sttError,
  sttLocale,
  onSttLocaleChange,
  onToggleListening,
  onClearCaptions,
}: ReverseModePanelProps) {
  const hasContent = finalCaptions.length > 0 || interimCaption.length > 0;

  return (
    <section
      aria-label="Two-Way Voice to Live Captions"
      className="studio-card mx-auto flex w-full max-w-5xl flex-1 flex-col overflow-hidden rounded-2xl sm:rounded-3xl min-h-[380px] sm:min-h-[480px]"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-indigo-400/15 bg-[#0a0f24]/60 px-4 py-3.5 sm:px-6 sm:py-4">
        <div className="flex items-center gap-3.5">
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-2xl transition-all ${
              isListening
                ? 'bg-gradient-to-br from-emerald-400 to-cyan-400 text-slate-950 shadow-lg shadow-emerald-500/30'
                : 'bg-gradient-to-br from-violet-500 to-indigo-500 text-white shadow-md shadow-violet-500/30'
            }`}
          >
            <ArrowRightLeft className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-lg font-extrabold tracking-tight text-white">
                Two-Way Voice Captions
              </h2>
              {isListening && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-[11px] font-bold text-emerald-200">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-ping" />
                  Listening
                </span>
              )}
            </div>
            <p className="text-xs text-indigo-200/75">
              Speak into the mic to show huge live captions for the deaf user.
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 rounded-xl border border-violet-400/35 bg-violet-500/15 px-3.5 py-2 text-xs font-semibold text-violet-100">
          <Globe className="h-3.5 w-3.5 text-violet-300" />
          <select
            value={sttLocale}
            onChange={(e) => onSttLocaleChange(e.target.value)}
            aria-label="Speech recognition language"
            className="bg-transparent font-bold text-white focus:outline-none cursor-pointer"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option
                key={opt.speechLocale}
                value={opt.speechLocale}
                className="bg-[#101633] text-slate-100"
              >
                {opt.name} ({opt.nativeName})
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Giant High-Contrast Live Captions Stage */}
      <div
        aria-live="polite"
        className="relative flex flex-1 flex-col justify-end space-y-4 overflow-y-auto bg-[radial-gradient(ellipse_at_bottom,_rgba(34,211,238,0.06),_rgba(2,6,23,0.92)_65%)] p-5 sm:p-10"
      >
        {!sttSupported ? (
          <div className="my-auto flex flex-col items-center px-4 text-center">
            <AlertTriangle className="mb-3 h-10 w-10 text-amber-400" />
            <p className="text-lg font-bold text-amber-200">
              Web Speech Recognition Unavailable
            </p>
            <p className="mt-1 max-w-md text-sm text-slate-400">
              Live microphone captions require Chrome or Edge with Web Speech API support.
            </p>
          </div>
        ) : !hasContent ? (
          <div className="my-auto flex flex-col items-center px-4 text-center">
            <div
              className={`mb-5 flex h-16 w-16 items-center justify-center rounded-full border transition-all ${
                isListening
                  ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300 shadow-xl shadow-emerald-500/20'
                  : 'border-slate-800 bg-slate-900/80 text-slate-500'
              }`}
            >
              <Mic className={`h-7 w-7 ${isListening ? 'animate-pulse' : ''}`} />
            </div>
            <p className="text-2xl sm:text-4xl font-extrabold tracking-tight text-slate-300">
              {isListening
                ? 'Listening — speak naturally now...'
                : 'Tap "Start Listening" to reply by voice'}
            </p>
            <p className="mt-2.5 max-w-lg text-sm text-slate-500">
              Your spoken words appear instantly in high-contrast typography readable from 6–8 feet away.
            </p>
          </div>
        ) : (
          <>
            {finalCaptions.map((line, index) => {
              const isLatest = index === finalCaptions.length - 1 && !interimCaption;
              return (
                <p
                  key={`${index}-${line.slice(0, 14)}`}
                  className={`font-extrabold leading-tight tracking-tight transition-colors ${
                    isLatest
                      ? 'text-3xl sm:text-5xl text-white'
                      : 'text-xl sm:text-2xl text-slate-400'
                  }`}
                >
                  {line}
                </p>
              );
            })}
            {interimCaption && (
              <p className="text-3xl sm:text-5xl font-extrabold leading-tight tracking-tight text-cyan-300">
                {interimCaption}
                <span className="ml-2 inline-block h-9 w-2 align-middle rounded-sm bg-cyan-400 animate-pulse" />
              </p>
            )}
          </>
        )}
      </div>

      {sttError && (
        <div className="border-t border-rose-500/30 bg-rose-950/50 px-6 py-2.5 text-xs font-medium text-rose-200">
          {sttError}
        </div>
      )}

      {/* Clean Footer Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5 sm:gap-3 border-t border-indigo-400/15 bg-[#0a0f24]/70 px-4 py-3.5 sm:px-6 sm:py-4">
        <button
          type="button"
          onClick={onToggleListening}
          disabled={!sttSupported}
          className={`w-full sm:w-auto sm:min-w-[260px] inline-flex min-h-[48px] items-center justify-center gap-2.5 rounded-2xl px-6 py-3.5 text-sm sm:text-base font-extrabold transition disabled:opacity-45 cursor-pointer ${
            isListening
              ? 'bg-gradient-to-r from-rose-500 to-pink-500 text-white shadow-lg shadow-rose-500/30 hover:brightness-110'
              : 'bg-gradient-to-r from-violet-400 via-indigo-400 to-cyan-400 text-slate-950 shadow-lg shadow-violet-500/25 hover:brightness-110'
          }`}
        >
          {isListening ? (
            <>
              <MicOff className="h-5 w-5" />
              Stop Listening
            </>
          ) : (
            <>
              <Mic className="h-5 w-5" />
              Start Listening
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onClearCaptions}
          disabled={!hasContent}
          className="inline-flex min-h-[44px] w-full sm:w-auto items-center justify-center gap-2 rounded-2xl border border-slate-800 bg-slate-900 px-4 py-3 text-sm font-semibold text-slate-300 transition hover:border-rose-500/50 hover:text-rose-200 disabled:opacity-35 cursor-pointer"
        >
          <Trash2 className="h-4 w-4" />
          Clear Captions
        </button>
      </div>
    </section>
  );
}
