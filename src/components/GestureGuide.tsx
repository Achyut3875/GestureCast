import { useState } from 'react';
import { BookOpen, ChevronDown, ChevronUp, Sparkles } from 'lucide-react';
import { BUILT_IN_GESTURES } from '../utils/gestureClassifier';
import { type CustomSign } from '../utils/knnTrainer';
import {
  type OutputLanguage,
  translateSingleSign,
} from '../utils/translations';

interface GestureGuideProps {
  activeLabel: string | null;
  customSigns: CustomSign[];
  language: OutputLanguage;
  onGoToTeach: () => void;
}

export function GestureGuide({
  activeLabel,
  customSigns,
  language,
  onGoToTeach,
}: GestureGuideProps) {
  const [isOpen, setIsOpen] = useState(true);

  return (
    <section
      aria-label="Quick Sign Guide"
      className="w-full rounded-2xl border border-slate-800/75 bg-slate-900/65 backdrop-blur-xl"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <button
          type="button"
          onClick={() => setIsOpen((prev) => !prev)}
          aria-expanded={isOpen}
          className="flex items-center gap-2 text-xs font-bold uppercase tracking-widest text-slate-300 transition hover:text-white cursor-pointer"
        >
          <BookOpen className="h-3.5 w-3.5 text-cyan-400" />
          <span>Quick Signs Guide</span>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-400">
            {BUILT_IN_GESTURES.length} Built-In
            {customSigns.length > 0 ? ` + ${customSigns.length} Custom` : ''}
          </span>
          {isOpen ? (
            <ChevronUp className="h-4 w-4 text-slate-400" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-400" />
          )}
        </button>

        <button
          type="button"
          onClick={onGoToTeach}
          className="inline-flex items-center gap-1.5 rounded-lg border border-fuchsia-500/30 bg-fuchsia-500/10 px-2.5 py-1 text-xs font-semibold text-fuchsia-200 transition hover:border-fuchsia-400/60 hover:bg-fuchsia-500/20 cursor-pointer"
        >
          <Sparkles className="h-3 w-3" />
          + Teach New Sign
        </button>
      </div>

      {isOpen && (
        <div className="border-t border-slate-800/70 px-4 py-3">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-5">
            {BUILT_IN_GESTURES.map((gesture) => {
              const isActive = activeLabel === gesture.label;
              const localized =
                language !== 'en'
                  ? translateSingleSign(gesture.label, language).display
                  : null;
              return (
                <div
                  key={gesture.id}
                  title={gesture.poseHint}
                  className={`group flex flex-col justify-between rounded-xl border p-2.5 transition-all duration-150 ${
                    isActive
                      ? 'border-cyan-400 bg-cyan-500/15 shadow-lg shadow-cyan-500/20 scale-[1.02]'
                      : 'border-slate-800/80 bg-slate-950/60 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <span
                      className="text-lg leading-none shrink-0 mt-0.5"
                      role="img"
                      aria-label={gesture.label}
                    >
                      {gesture.emoji}
                    </span>
                    <div className="min-w-0">
                      <div
                        className={`text-xs sm:text-sm font-bold leading-tight ${
                          isActive ? 'text-cyan-200' : 'text-white'
                        }`}
                      >
                        {gesture.label}
                      </div>
                      {localized && (
                        <div className="mt-0.5 text-[11px] font-semibold leading-snug text-cyan-300/90">
                          {localized}
                        </div>
                      )}
                    </div>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-snug text-slate-400 group-hover:text-slate-300">
                    {gesture.poseHint}
                  </p>
                </div>
              );
            })}
          </div>

          {customSigns.length > 0 && (
            <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-slate-800/70 pt-2.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-fuchsia-300">
                Custom Taught:
              </span>
              {customSigns.map((sign) => {
                const isActive = activeLabel === sign.label;
                return (
                  <span
                    key={sign.id}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold transition ${
                      isActive
                        ? 'border-fuchsia-400 bg-fuchsia-500/25 text-white shadow-md shadow-fuchsia-500/20'
                        : 'border-fuchsia-500/30 bg-fuchsia-950/30 text-fuchsia-200'
                    }`}
                  >
                    <span>✨</span>
                    <span>{sign.label}</span>
                  </span>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
