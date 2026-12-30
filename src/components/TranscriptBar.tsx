import { useState } from 'react';
import {
  Check,
  Clock,
  Copy,
  Gauge,
  Loader2,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { type FacialExpression } from '../utils/faceCues';
import {
  LANGUAGE_OPTIONS,
  type OutputLanguage,
} from '../utils/translations';

export interface TranscriptToken {
  id: string;
  text: string;
  source: 'gru' | 'builtin' | 'custom' | 'manual';
  confidence?: number;
  emoji?: string;
}

interface TranscriptBarProps {
  tokens: TranscriptToken[];
  translatedSentence: string;
  secondaryEnglish?: string;
  translationSource: 'llm' | 'fallback' | null;
  isTranslating: boolean;
  autoTranslateRemainingMs: number | null;
  language: OutputLanguage;
  activeTone: FacialExpression;
  autoSpeak: boolean;
  onToggleAutoSpeak: () => void;
  rate: number;
  onRateChange: (rate: number) => void;
  isSpeaking: boolean;
  onTranslateAndSpeak: () => void;
  onRemoveToken: (id: string) => void;
  onClear: () => void;
}

export function TranscriptBar({
  tokens,
  translatedSentence,
  secondaryEnglish,
  translationSource,
  isTranslating,
  autoTranslateRemainingMs,
  language,
  activeTone,
  autoSpeak,
  onToggleAutoSpeak,
  rate,
  onRateChange,
  isSpeaking,
  onTranslateAndSpeak,
  onRemoveToken,
  onClear,
}: TranscriptBarProps) {
  const [copied, setCopied] = useState(false);
  const langMeta = LANGUAGE_OPTIONS.find((l) => l.code === language);

  const copyText =
    translatedSentence || tokens.map((t) => t.text).join(' ');

  const handleCopy = async () => {
    if (!copyText) return;
    try {
      await navigator.clipboard.writeText(copyText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      const area = document.createElement('textarea');
      area.value = copyText;
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      document.body.removeChild(area);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <section
      aria-label="Gloss Buffer and Translated Sentence"
      className={`w-full rounded-3xl border bg-slate-900/80 p-5 shadow-2xl shadow-black/45 backdrop-blur-2xl transition-colors ${
        translatedSentence
          ? 'border-cyan-500/35'
          : 'border-slate-800/80'
      }`}
    >
      {/* Top Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/75 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full transition-colors ${
              isSpeaking
                ? 'bg-emerald-400 shadow-[0_0_12px_#34d399] animate-pulse'
                : translatedSentence
                  ? 'bg-cyan-400'
                  : 'bg-slate-600'
            }`}
          />
          <span className="text-xs font-bold uppercase tracking-widest text-slate-400">
            Live Sentence Output
          </span>

          {langMeta && language !== 'en' && (
            <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-bold text-cyan-200">
              {langMeta.nativeName}
            </span>
          )}

          {translationSource && translatedSentence && (
            <span
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-bold ${
                translationSource === 'llm'
                  ? 'border-fuchsia-400/40 bg-fuchsia-500/15 text-fuchsia-200'
                  : 'border-emerald-400/35 bg-emerald-500/15 text-emerald-200'
              }`}
            >
              <Sparkles className="h-3 w-3" />
              {translationSource === 'llm' ? 'Gemini AI' : 'Smart Grammar'}
            </span>
          )}

          {activeTone !== 'neutral' && (
            <span
              className={`rounded-md border px-2 py-0.5 text-[11px] font-bold ${
                activeTone === 'question'
                  ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                  : 'border-rose-400/40 bg-rose-500/15 text-rose-200'
              }`}
            >
              {activeTone === 'question' ? 'Question (?)' : 'Urgent (!)'}
            </span>
          )}

          {autoTranslateRemainingMs !== null && (
            <span className="inline-flex items-center gap-1 rounded-md border border-amber-400/40 bg-amber-950/50 px-2 py-0.5 font-mono text-[11px] font-bold text-amber-200">
              <Clock className="h-3 w-3" />
              Translating in {(autoTranslateRemainingMs / 1000).toFixed(1)}s
            </span>
          )}
        </div>

        {/* Auto-Speak + Voice Speed */}
        <div className="flex flex-wrap items-center gap-2.5">
          <label className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/75 px-3 py-1.5 text-xs text-slate-300">
            <Gauge className="h-3.5 w-3.5 text-cyan-400" />
            <input
              type="range"
              min={0.6}
              max={1.6}
              step={0.1}
              value={rate}
              onChange={(e) => onRateChange(parseFloat(e.target.value))}
              aria-label="Speech speed"
              className="w-20 accent-cyan-400 cursor-pointer"
            />
            <span className="w-8 text-right font-mono text-xs font-semibold text-cyan-300">
              {rate.toFixed(1)}x
            </span>
          </label>

          <button
            type="button"
            onClick={onToggleAutoSpeak}
            aria-pressed={autoSpeak}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
              autoSpeak
                ? 'border-emerald-500/35 bg-emerald-950/40 text-emerald-200 hover:bg-emerald-950/60'
                : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            {autoSpeak ? (
              <>
                <Volume2 className="h-3.5 w-3.5 text-emerald-400" />
                Auto-Speak On
              </>
            ) : (
              <>
                <VolumeX className="h-3.5 w-3.5" />
                Auto-Speak Off
              </>
            )}
          </button>
        </div>
      </div>

      {/* Gloss Buffer Chips */}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Gloss Buffer:
        </span>
        {tokens.length === 0 ? (
          <span className="text-xs text-slate-500">
            Sign words or click a test sentence above — pause 1.8s with hands down or click "Translate &amp; Speak".
          </span>
        ) : (
          tokens.map((tok) => (
            <button
              key={tok.id}
              type="button"
              onClick={() => onRemoveToken(tok.id)}
              title="Click to remove"
              className={`group inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs sm:text-sm font-bold transition hover:border-rose-400/70 hover:bg-rose-950/50 hover:text-rose-100 cursor-pointer ${
                tok.source === 'gru'
                  ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-100'
                  : tok.source === 'custom'
                    ? 'border-fuchsia-500/40 bg-fuchsia-950/40 text-fuchsia-100'
                    : 'border-cyan-500/40 bg-cyan-950/40 text-cyan-100'
              }`}
            >
              <span>{tok.text}</span>
              {typeof tok.confidence === 'number' && (
                <span className="font-mono text-[10px] opacity-70">
                  {Math.round(tok.confidence * 100)}%
                </span>
              )}
              <X className="h-3 w-3 opacity-60 group-hover:opacity-100" />
            </button>
          ))
        )}
      </div>

      {/* Translated Sentence + Action Buttons */}
      <div className="mt-3.5 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div
          aria-live="polite"
          className="min-h-[72px] flex-1 rounded-2xl border border-slate-800/80 bg-slate-950/85 px-5 py-3.5"
        >
          {isTranslating ? (
            <div className="flex h-full items-center gap-2.5 text-lg font-semibold text-cyan-300">
              <Loader2 className="h-5 w-5 animate-spin" />
              <span>Translating glosses into natural English...</span>
            </div>
          ) : translatedSentence ? (
            <div className="space-y-1">
              <div className="text-2xl sm:text-3xl md:text-4xl font-extrabold tracking-tight text-white leading-snug">
                {translatedSentence}
              </div>
              {secondaryEnglish && secondaryEnglish !== translatedSentence && (
                <div className="text-sm font-semibold text-cyan-300/90">
                  {secondaryEnglish}
                </div>
              )}
            </div>
          ) : (
            <div className="flex h-full items-center text-base sm:text-lg font-medium text-slate-500">
              {tokens.length > 0
                ? 'Click "Translate & Speak" (or pause 1.8s) to generate the full spoken sentence.'
                : 'Translated sentence will appear here in high-contrast text.'}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onTranslateAndSpeak}
            disabled={tokens.length === 0 || isTranslating}
            className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-5 py-3 text-sm font-extrabold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
          >
            {isTranslating ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Volume2 className={`h-4 w-4 ${isSpeaking ? 'animate-pulse' : ''}`} />
            )}
            Translate &amp; Speak
          </button>

          <button
            type="button"
            onClick={handleCopy}
            disabled={!copyText}
            className="inline-flex items-center gap-1.5 rounded-2xl border border-slate-800 bg-slate-900 px-4 py-3 text-sm font-semibold text-slate-200 transition hover:border-cyan-400/50 hover:text-white disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="h-4 w-4 text-emerald-400" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-4 w-4" />
                Copy
              </>
            )}
          </button>

          <button
            type="button"
            onClick={onClear}
            disabled={tokens.length === 0 && !translatedSentence}
            className="inline-flex items-center gap-1.5 rounded-2xl border border-slate-800 bg-slate-950 px-4 py-3 text-sm font-semibold text-slate-400 transition hover:border-rose-500/50 hover:bg-rose-950/40 hover:text-rose-200 disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
          >
            <Trash2 className="h-4 w-4" />
            Clear
          </button>
        </div>
      </div>
    </section>
  );
}
