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
      className="mx-auto flex w-full max-w-5xl flex-1 flex-col overflow-hidden rounded-3xl border border-slate-800/80 bg-slate-900/75 shadow-2xl shadow-black/50 backdrop-blur-2xl min-h-[480px]"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 bg-slate-950/40 px-6 py-4">
        <div className="flex items-center gap-3.5">
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-2xl border transition-all ${
              isListening
                ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-300 shadow-lg shadow-emerald-500/20'
                : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
            }`}
          >
            <ArrowRightLeft className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-lg font-extrabold tracking-tight text-white">
                Two-Way Conversation Bridge
              </h2>
              {isListening && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-[11px] font-bold text-emerald-300">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-ping" />
                  Listening
                </span>
              )}
            </div>
            <p className="text-xs text-slate-400">
              For the hearing speaker: speak into the mic so the deaf user can read huge live captions on screen.
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-950/90 px-3.5 py-2 text-xs font-semibold text-slate-200">
          <Globe className="h-3.5 w-3.5 text-cyan-400" />
          <span className="text-slate-400">Spoken Language:</span>
          <select
            value={sttLocale}
            onChange={(e) => onSttLocaleChange(e.target.value)}
            aria-label="Speech recognition language"
            className="bg-transparent font-bold text-cyan-200 focus:outline-none cursor-pointer"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option
                key={opt.speechLocale}
                value={opt.speechLocale}
                className="bg-slate-900 text-slate-100"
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
        className="relative flex flex-1 flex-col justify-end space-y-4 overflow-y-auto bg-[radial-gradient(ellipse_at_bottom,_rgba(34,211,238,0.06),_rgba(2,6,23,0.92)_65%)] p-8 sm:p-10"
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
      <div className="flex items-center justify-between gap-3 border-t border-slate-800/80 bg-slate-950/60 px-6 py-4">
        <button
          type="button"
          onClick={onToggleListening}
          disabled={!sttSupported}
          className={`flex-1 sm:flex-none sm:min-w-[260px] inline-flex items-center justify-center gap-2.5 rounded-2xl px-6 py-3.5 text-sm sm:text-base font-extrabold transition disabled:opacity-45 cursor-pointer ${
            isListening
              ? 'bg-rose-500 text-white shadow-lg shadow-rose-500/25 hover:bg-rose-400'
              : 'bg-gradient-to-r from-cyan-400 to-emerald-400 text-slate-950 shadow-lg shadow-cyan-500/20 hover:brightness-110'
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
          className="inline-flex items-center gap-2 rounded-2xl border border-slate-800 bg-slate-900 px-4 py-3.5 text-sm font-semibold text-slate-300 transition hover:border-rose-500/50 hover:text-rose-200 disabled:opacity-35 cursor-pointer"
        >
          <Trash2 className="h-4 w-4" />
          Clear Captions
        </button>
      </div>
    </section>
  );
}
