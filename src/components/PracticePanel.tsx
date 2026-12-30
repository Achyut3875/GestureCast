import {
  type MutableRefObject,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';
import {
  ArrowRight,
  Award,
  CheckCircle2,
  Flame,
  GraduationCap,
  Sparkles,
  Volume2,
} from 'lucide-react';
import {
  BUILT_IN_GESTURES,
  type Point3D,
  type PracticeEvaluation,
  evaluatePoseSimilarity,
} from '../utils/gestureClassifier';

interface PracticePanelProps {
  isCameraActive: boolean;
  onRequestStartCamera: () => void;
  latestLandmarksRef: MutableRefObject<Point3D[] | null>;
  onSuccessChime: () => void;
  onSpeakWord: (word: string) => void;
}

interface ConfettiParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  color: string;
  size: number;
  rot: number;
  vRot: number;
  life: number;
}

const CONFETTI_COLORS = ['#22d3ee', '#34d399', '#fbbf24', '#e879f9', '#f8fafc'];

export function PracticePanel({
  isCameraActive,
  onRequestStartCamera,
  latestLandmarksRef,
  onSuccessChime,
  onSpeakWord,
}: PracticePanelProps) {
  const [targetIndex, setTargetIndex] = useState(0);
  const [evaluation, setEvaluation] = useState<PracticeEvaluation>({
    score: 0,
    feedback: 'Show your hand to the camera to begin',
    isMatched: false,
  });
  const [masteredIds, setMasteredIds] = useState<string[]>([]);
  const [streak, setStreak] = useState(0);
  const [celebrating, setCelebrating] = useState(false);

  const confettiCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const holdHitStartRef = useRef<number | null>(null);
  const celebratedTargetRef = useRef<string | null>(null);

  const target = BUILT_IN_GESTURES[targetIndex];

  const triggerConfetti = useCallback(() => {
    const canvas = confettiCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;

    const particles: ConfettiParticle[] = Array.from({ length: 64 }, () => {
      const angle = -Math.PI / 2 + (Math.random() - 0.5) * 1.4;
      const speed = 4 + Math.random() * 7;
      return {
        x: canvas.width / 2,
        y: canvas.height * 0.42,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 2,
        color: CONFETTI_COLORS[Math.floor(Math.random() * CONFETTI_COLORS.length)],
        size: 5 + Math.random() * 5,
        rot: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 0.25,
        life: 1,
      };
    });

    let frameId = 0;
    const animate = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      let alive = false;
      for (const p of particles) {
        p.x += p.vx;
        p.y += p.vy;
        p.vy += 0.22;
        p.rot += p.vRot;
        p.life -= 0.018;
        if (p.life > 0) {
          alive = true;
          ctx.save();
          ctx.globalAlpha = Math.max(0, p.life);
          ctx.translate(p.x, p.y);
          ctx.rotate(p.rot);
          ctx.fillStyle = p.color;
          ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.65);
          ctx.restore();
        }
      }
      if (alive) {
        frameId = requestAnimationFrame(animate);
      } else {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    };
    frameId = requestAnimationFrame(animate);
    window.setTimeout(() => cancelAnimationFrame(frameId), 1900);
  }, []);

  // Reset per-sign latch when changing target
  useEffect(() => {
    holdHitStartRef.current = null;
    celebratedTargetRef.current = null;
    setCelebrating(false);
  }, [target.id]);

  // Smooth real-time pose scoring loop (~20Hz)
  useEffect(() => {
    if (!isCameraActive) {
      setEvaluation({
        score: 0,
        feedback: 'Start the camera to score your sign in real time',
        isMatched: false,
      });
      return;
    }

    const timer = window.setInterval(() => {
      const lm = latestLandmarksRef.current;
      const result = evaluatePoseSimilarity(lm, target.id);
      setEvaluation(result);

      if (result.score >= 90) {
        const now = performance.now();
        if (holdHitStartRef.current === null) {
          holdHitStartRef.current = now;
        } else if (
          now - holdHitStartRef.current >= 450 &&
          celebratedTargetRef.current !== target.id
        ) {
          celebratedTargetRef.current = target.id;
          setCelebrating(true);
          setStreak((s) => s + 1);
          setMasteredIds((prev) =>
            prev.includes(target.id) ? prev : [...prev, target.id]
          );
          onSuccessChime();
          onSpeakWord(target.label);
          triggerConfetti();
        }
      } else {
        holdHitStartRef.current = null;
      }
    }, 55);

    return () => window.clearInterval(timer);
  }, [
    isCameraActive,
    latestLandmarksRef,
    onSpeakWord,
    onSuccessChime,
    target.id,
    target.label,
    triggerConfetti,
  ]);

  const handleNextSign = () => {
    setTargetIndex((prev) => (prev + 1) % BUILT_IN_GESTURES.length);
  };

  const scoreBarColor =
    evaluation.score >= 90
      ? 'from-emerald-400 to-cyan-300'
      : evaluation.score >= 65
        ? 'from-cyan-400 to-sky-400'
        : 'from-amber-400 to-orange-400';

  return (
    <section
      aria-label="Interactive Practice Mode"
      className="relative flex h-full flex-col overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/85 p-5 shadow-2xl shadow-black/50 backdrop-blur-xl"
    >
      {/* Celebratory Confetti Overlay Canvas */}
      <canvas
        ref={confettiCanvasRef}
        className="pointer-events-none absolute inset-0 z-30 h-full w-full"
      />

      {/* Header + Mastery Streak */}
      <div className="flex items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-400/35 bg-emerald-500/15 text-emerald-300">
            <GraduationCap className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-lg font-extrabold tracking-tight text-white">
              Interactive Practice Mirror
            </h2>
            <p className="text-xs text-slate-400">
              Hit 90%+ match for instant feedback &amp; mastery badge
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/35 bg-amber-500/15 px-2.5 py-1 text-xs font-bold text-amber-200">
            <Flame className="h-3.5 w-3.5 text-amber-400" />
            {streak}
          </span>
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 font-mono text-xs font-bold text-emerald-200">
            <Award className="h-3.5 w-3.5 text-emerald-400" />
            {masteredIds.length}/{BUILT_IN_GESTURES.length}
          </span>
        </div>
      </div>

      {/* Target Sign Prompt Card */}
      <div
        className={`mt-4 rounded-2xl border p-4 transition-all ${
          celebrating
            ? 'border-emerald-400 bg-emerald-950/50 shadow-lg shadow-emerald-500/20'
            : 'border-slate-800 bg-slate-950/75'
        }`}
      >
        <div className="flex items-center justify-between gap-3">
          <div>
            <div className="text-[11px] font-bold uppercase tracking-widest text-cyan-400">
              Try Signing
            </div>
            <div className="mt-0.5 flex items-center gap-2.5">
              <span className="text-4xl leading-none" role="img" aria-label={target.label}>
                {target.emoji}
              </span>
              <span className="text-3xl font-extrabold tracking-tight text-white">
                {target.label}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onSpeakWord(target.label)}
            title="Hear pronunciation"
            className="rounded-xl border border-slate-700 bg-slate-900 p-2.5 text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300 cursor-pointer"
          >
            <Volume2 className="h-4 w-4" />
          </button>
        </div>

        {/* Step-by-step visual guide */}
        <ul className="mt-3.5 space-y-1.5 border-t border-slate-800/80 pt-3">
          {target.visualSteps.map((step, i) => (
            <li key={step} className="flex items-center gap-2 text-xs text-slate-300">
              <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-slate-800 font-mono text-[10px] font-bold text-cyan-300">
                {i + 1}
              </span>
              <span>{step}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* Live Match % Score Meter */}
      <div className="mt-4 rounded-2xl border border-slate-800 bg-slate-950/75 p-4">
        <div className="flex items-baseline justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
            Live Pose Accuracy
          </span>
          <span
            className={`font-mono text-2xl font-extrabold ${
              evaluation.score >= 90
                ? 'text-emerald-300'
                : evaluation.score >= 65
                  ? 'text-cyan-300'
                  : 'text-amber-300'
            }`}
          >
            {evaluation.score}%
          </span>
        </div>

        <div className="mt-2.5 h-3.5 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            className={`h-full rounded-full bg-gradient-to-r transition-all duration-100 ${scoreBarColor}`}
            style={{ width: `${evaluation.score}%` }}
          />
        </div>

        <div className="mt-3 flex items-center justify-between gap-2">
          <p
            className={`text-xs sm:text-sm font-semibold ${
              celebrating ? 'text-emerald-300' : 'text-slate-200'
            }`}
          >
            {celebrating ? (
              <span className="inline-flex items-center gap-1.5">
                <Sparkles className="h-4 w-4 text-emerald-400" />
                Mastered "{target.label}"! Awesome job!
              </span>
            ) : (
              evaluation.feedback
            )}
          </p>

          {!isCameraActive && (
            <button
              type="button"
              onClick={onRequestStartCamera}
              className="shrink-0 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-cyan-300 cursor-pointer"
            >
              Start Camera
            </button>
          )}
        </div>
      </div>

      {/* Quick Sign Picker Pills */}
      <div className="mt-4 flex-1">
        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Select Target Sign
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {BUILT_IN_GESTURES.map((g, idx) => {
            const isCurrent = idx === targetIndex;
            const isMastered = masteredIds.includes(g.id);
            return (
              <button
                key={g.id}
                type="button"
                onClick={() => setTargetIndex(idx)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                  isCurrent
                    ? 'border-cyan-400 bg-cyan-500/20 text-white'
                    : isMastered
                      ? 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200 hover:border-emerald-400'
                      : 'border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700'
                }`}
              >
                <span>{g.emoji}</span>
                <span>{g.label}</span>
                {isMastered && <CheckCircle2 className="h-3 w-3 text-emerald-400" />}
              </button>
            );
          })}
        </div>
      </div>

      {/* Next Challenge Button */}
      <div className="mt-4 pt-3 border-t border-slate-800">
        <button
          type="button"
          onClick={handleNextSign}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-5 py-3 text-sm font-extrabold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 cursor-pointer"
        >
          <span>Next Sign Challenge</span>
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </section>
  );
}
