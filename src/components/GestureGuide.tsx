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

const CARD_TINTS = [
  'border-cyan-400/30 bg-cyan-500/10 hover:border-cyan-400/60',
  'border-emerald-400/30 bg-emerald-500/10 hover:border-emerald-400/60',
  'border-amber-400/30 bg-amber-500/10 hover:border-amber-400/60',
  'border-rose-400/30 bg-rose-500/10 hover:border-rose-400/60',
  'border-violet-400/30 bg-violet-500/10 hover:border-violet-400/60',
  'border-pink-400/30 bg-pink-500/10 hover:border-pink-400/60',
  'border-sky-400/30 bg-sky-500/10 hover:border-sky-400/60',
  'border-teal-400/30 bg-teal-500/10 hover:border-teal-400/60',
  'border-indigo-400/30 bg-indigo-500/10 hover:border-indigo-400/60',
  'border-orange-400/30 bg-orange-500/10 hover:border-orange-400/60',
];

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
      className="studio-card w-full rounded-2xl"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <button
          type="button"
          onClick={() => setIsOpen((prev) => !prev)}
          aria-expanded={isOpen}
          className="flex items-center gap-2 text-xs font-extrabold uppercase tracking-widest text-indigo-100 transition hover:text-white cursor-pointer"
        >
          <BookOpen className="h-3.5 w-3.5 text-amber-300" />
          <span>Quick Signs Guide</span>
          <span className="rounded-full bg-indigo-500/25 px-2 py-0.5 font-mono text-[10px] font-bold text-indigo-200">
            {BUILT_IN_GESTURES.length}
            {customSigns.length > 0 ? ` + ${customSigns.length}` : ''}
          </span>
          {isOpen ? (
            <ChevronUp className="h-4 w-4 text-indigo-300" />
          ) : (
            <ChevronDown className="h-4 w-4 text-indigo-300" />
          )}
        </button>

        <button
          type="button"
          onClick={onGoToTeach}
          className="inline-flex items-center gap-1.5 rounded-xl border border-pink-400/40 bg-pink-500/15 px-3 py-1 text-xs font-bold text-pink-100 transition hover:bg-pink-500/25 cursor-pointer"
        >
          <Sparkles className="h-3.5 w-3.5 text-pink-300" />
          + Teach New Sign
        </button>
      </div>

      {isOpen && (
        <div className="border-t border-indigo-400/15 px-4 py-3">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-5">
            {BUILT_IN_GESTURES.map((gesture, index) => {
              const isActive = activeLabel === gesture.label;
              const localized =
                language !== 'en'
                  ? translateSingleSign(gesture.label, language).display
                  : null;
              return (
                <div
                  key={gesture.id}
                  title={gesture.poseHint}
                  className={`group flex flex-col justify-between rounded-2xl border p-3 transition-all duration-150 ${
                    isActive
                      ? 'border-cyan-300 bg-cyan-500/25 shadow-lg shadow-cyan-500/25 scale-[1.02]'
                      : CARD_TINTS[index % CARD_TINTS.length]
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <span
                      className="mt-0.5 shrink-0 text-xl leading-none"
                      role="img"
                      aria-label={gesture.label}
                    >
                      {gesture.emoji}
                    </span>
                    <div className="min-w-0">
                      <div
                        className={`text-xs sm:text-sm font-extrabold leading-tight ${
                          isActive ? 'text-cyan-100' : 'text-white'
                        }`}
                      >
                        {gesture.label}
                      </div>
                      {localized && (
                        <div className="mt-0.5 text-[11px] font-semibold leading-snug text-amber-200">
                          {localized}
                        </div>
                      )}
                    </div>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-snug text-slate-300/85">
                    {gesture.poseHint}
                  </p>
                </div>
              );
            })}
          </div>

          {customSigns.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-indigo-400/15 pt-2.5">
              <span className="text-[11px] font-bold uppercase tracking-wider text-pink-300">
                Your Signs:
              </span>
              {customSigns.map((sign) => {
                const isActive = activeLabel === sign.label;
                return (
                  <span
                    key={sign.id}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold transition ${
                      isActive
                        ? 'border-pink-300 bg-pink-500/30 text-white shadow-md shadow-pink-500/25'
                        : 'border-pink-400/40 bg-pink-500/15 text-pink-100'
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
