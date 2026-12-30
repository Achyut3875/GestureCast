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

const CHIP_PALETTE = [
  'border-cyan-400/45 bg-cyan-500/15 text-cyan-100',
  'border-violet-400/45 bg-violet-500/15 text-violet-100',
  'border-emerald-400/45 bg-emerald-500/15 text-emerald-100',
  'border-pink-400/45 bg-pink-500/15 text-pink-100',
  'border-amber-400/45 bg-amber-500/15 text-amber-100',
];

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
      aria-label="Live Sentence Output"
      className={`studio-card w-full rounded-2xl sm:rounded-3xl p-4 sm:p-5 transition-colors ${
        translatedSentence ? '!border-cyan-400/45' : ''
      }`}
    >
      {/* Clean Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-indigo-400/15">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full transition-colors ${
              isSpeaking
                ? 'bg-emerald-400 shadow-[0_0_12px_#34d399] animate-pulse'
                : translatedSentence
                  ? 'bg-cyan-400'
                  : 'bg-indigo-400/40'
            }`}
          />
          <span className="text-xs font-extrabold uppercase tracking-widest text-indigo-200/80">
            Spoken Sentence
          </span>

          {langMeta && language !== 'en' && (
            <span className="rounded-full border border-violet-400/40 bg-violet-500/20 px-2.5 py-0.5 text-[11px] font-bold text-violet-100">
              {langMeta.nativeName}
            </span>
          )}

          {translationSource === 'llm' && translatedSentence && (
            <span className="inline-flex items-center gap-1 rounded-full border border-pink-400/40 bg-pink-500/15 px-2.5 py-0.5 text-[11px] font-bold text-pink-200">
              <Sparkles className="h-3 w-3" />
              AI Enhanced
            </span>
          )}

          {activeTone !== 'neutral' && (
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                activeTone === 'question'
                  ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
                  : 'border-rose-400/45 bg-rose-500/15 text-rose-200'
              }`}
            >
              {activeTone === 'question' ? 'Question (?)' : 'Urgent (!)'}
            </span>
          )}

          {autoTranslateRemainingMs !== null && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-400/45 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] font-bold text-amber-200">
              <Clock className="h-3 w-3" />
              Speaking in {(autoTranslateRemainingMs / 1000).toFixed(1)}s
            </span>
          )}
        </div>

        {/* Voice Speed + Auto-Speak */}
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 rounded-xl border border-indigo-400/20 bg-[#0a0f24]/85 px-3 py-1.5 text-xs text-slate-200">
            <Gauge className="h-3.5 w-3.5 text-cyan-300" />
            <input
              type="range"
              min={0.6}
              max={1.6}
              step={0.1}
              value={rate}
              onChange={(e) => onRateChange(parseFloat(e.target.value))}
              aria-label="Speech speed"
              className="w-16 sm:w-20 accent-cyan-400 cursor-pointer"
            />
            <span className="w-7 text-right font-mono text-xs font-bold text-cyan-300">
              {rate.toFixed(1)}x
            </span>
          </label>

          <button
            type="button"
            onClick={onToggleAutoSpeak}
            aria-pressed={autoSpeak}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition cursor-pointer ${
              autoSpeak
                ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25'
                : 'border-indigo-400/20 bg-[#0a0f24]/80 text-slate-400 hover:text-white'
            }`}
          >
            {autoSpeak ? (
              <>
                <Volume2 className="h-3.5 w-3.5 text-emerald-300" />
                Voice On
              </>
            ) : (
              <>
                <VolumeX className="h-3.5 w-3.5" />
                Voice Muted
              </>
            )}
          </button>
        </div>
      </div>

      {/* Colorful Detected Word Chips (only shown when words exist) */}
      {tokens.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-bold uppercase tracking-wider text-indigo-300/65">
            Words:
          </span>
          {tokens.map((tok, index) => (
            <button
              key={tok.id}
              type="button"
              onClick={() => onRemoveToken(tok.id)}
              title="Click to remove"
              className={`group inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs sm:text-sm font-bold transition hover:border-rose-400/70 hover:bg-rose-500/25 hover:text-rose-100 cursor-pointer ${
                CHIP_PALETTE[index % CHIP_PALETTE.length]
              }`}
            >
              <span>{tok.text}</span>
              <X className="h-3 w-3 opacity-60 group-hover:opacity-100" />
            </button>
          ))}
        </div>
      )}

      {/* Big High-Contrast Sentence + Crisp Actions */}
      <div className="mt-3.5 flex flex-col gap-3.5 lg:flex-row lg:items-center lg:justify-between">
        <div
          aria-live="polite"
          className="min-h-[68px] flex-1 rounded-2xl border border-indigo-300/15 bg-[#0a0f24]/85 px-5 py-3.5"
        >
          {isTranslating ? (
            <div className="flex h-full items-center gap-2.5 text-lg font-bold text-cyan-300">
              <Loader2 className="h-5 w-5 animate-spin" />
              <span>Building natural sentence...</span>
            </div>
          ) : translatedSentence ? (
            <div className="space-y-1">
              <div className="text-2xl sm:text-3xl md:text-4xl font-extrabold tracking-tight text-white leading-snug">
                {translatedSentence}
              </div>
              {secondaryEnglish && secondaryEnglish !== translatedSentence && (
                <div className="text-sm font-semibold text-violet-300">
                  {secondaryEnglish}
                </div>
              )}
            </div>
          ) : (
            <div className="flex h-full items-center text-base sm:text-lg font-medium text-indigo-200/50">
              {tokens.length > 0
                ? 'Click "Speak" (or pause briefly) to turn these words into a full sentence.'
                : 'Sign into the camera or tap a sample sentence to see & hear it here.'}
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 sm:flex sm:flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onTranslateAndSpeak}
            disabled={tokens.length === 0 || isTranslating}
            className="bg-cta-gradient col-span-2 sm:col-span-1 inline-flex min-h-[44px] items-center justify-center gap-2 rounded-2xl px-5 py-3 text-sm font-extrabold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:brightness-110 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
          >
            {isTranslating ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Volume2 className={`h-4 w-4 ${isSpeaking ? 'animate-pulse' : ''}`} />
            )}
            Speak
          </button>

          <button
            type="button"
            onClick={handleCopy}
            disabled={!copyText}
            className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-2xl border border-indigo-400/25 bg-indigo-500/15 px-4 py-3 text-sm font-bold text-indigo-100 transition hover:bg-indigo-500/25 disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="h-4 w-4 text-emerald-300" />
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
            className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-2xl border border-rose-400/25 bg-rose-500/10 px-4 py-3 text-sm font-bold text-rose-200 transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
          >
            <Trash2 className="h-4 w-4" />
            Clear
          </button>
        </div>
      </div>
    </section>
  );
}
