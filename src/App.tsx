import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRightLeft,
  Camera,
  CameraOff,
  GraduationCap,
  Hand,
  Sparkles,
  Subtitles,
} from 'lucide-react';
import {
  type ActiveDetection,
  type RecognitionMode,
  type StudioMode,
  type TelemetryData,
  type TrackingStatus,
  WebcamStage,
} from './components/WebcamStage';
import { TelemetryStrip } from './components/TelemetryStrip';
import { GestureGuide } from './components/GestureGuide';
import { WordPredictionPanel } from './components/WordPredictionPanel';
import {
  TranscriptBar,
  type TranscriptToken,
} from './components/TranscriptBar';
import { TeachPanel } from './components/TeachPanel';
import { PracticePanel } from './components/PracticePanel';
import { ReverseModePanel } from './components/ReverseModePanel';
import { useSpeech } from './hooks/useSpeech';
import {
  type ClassificationResult,
  type Point3D,
} from './utils/gestureClassifier';
import { type FacialExpression } from './utils/faceCues';
import {
  type CustomSign,
  loadCustomSigns,
  saveCustomSigns,
} from './utils/knnTrainer';
import {
  type OutputLanguage,
  buildLocalizedSentence,
  localizeIslSentence,
  translateSingleSign,
} from './utils/translations';
import {
  type BackendHealth,
  WORD_NUM_FEATURES,
  WORD_SEQ_LEN,
  type WordPredictionResult,
  checkBackendHealth,
  translateGlossSentence,
} from './utils/apiClassifier';

const AUTO_TRANSLATE_DELAY_MS = 1800;

const INITIAL_TELEMETRY: TelemetryData = {
  fps: 0,
  handConfidence: null,
  delegate: 'GPU',
  faceActive: false,
  faceCue: {
    faceDetected: false,
    expression: 'neutral',
    browRaiseScore: 0,
    browFurrowScore: 0,
    headGesture: null,
    label: 'Standby',
  },
  lighting: 'good',
  handsCount: 0,
};

const TABS: Array<{
  id: StudioMode;
  label: string;
  hint: string;
  icon: typeof Subtitles;
}> = [
  {
    id: 'translate',
    label: 'Translate',
    hint: 'Sign language to sentences & voice',
    icon: Subtitles,
  },
  {
    id: 'teach',
    label: 'Teach',
    hint: 'Record & train your own custom signs in 2s',
    icon: Sparkles,
  },
  {
    id: 'practice',
    label: 'Practice',
    hint: 'Gamified mirror with live match % coaching',
    icon: GraduationCap,
  },
  {
    id: 'twoway',
    label: 'Two-Way',
    hint: 'Hearing person speaks → huge live captions for deaf user',
    icon: ArrowRightLeft,
  },
];

export default function App() {
  const latestLandmarksRef = useRef<Point3D[] | null>(null);
  const latestHolisticFrameRef = useRef<number[] | null>(null);

  const [activeTab, setActiveTab] = useState<StudioMode>('translate');
  const [recognitionMode, setRecognitionMode] =
    useState<RecognitionMode>('isl-words');
  const [backendHealth, setBackendHealth] = useState<BackendHealth>({
    status: 'connecting',
    modelLoaded: false,
    seqLen: WORD_SEQ_LEN,
    numFeatures: WORD_NUM_FEATURES,
    numClasses: 0,
    classes: [],
    valAccuracy: null,
    geminiEnabled: false,
  });

  const [isCameraActive, setIsCameraActive] = useState(false);
  const [handsVisible, setHandsVisible] = useState(false);
  const [trackingStatus, setTrackingStatus] = useState<TrackingStatus>('idle');
  const [telemetry, setTelemetry] = useState<TelemetryData>(INITIAL_TELEMETRY);
  const [activeDetection, setActiveDetection] =
    useState<ActiveDetection | null>(null);

  // Word BiGRU Live Prediction & 2s Segmented Capture
  const [wordPrediction, setWordPrediction] =
    useState<WordPredictionResult | null>(null);
  const [wordBufferSize, setWordBufferSize] = useState(0);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.55);
  const [captureTriggerId, setCaptureTriggerId] = useState(0);
  const [isCapturingWord, setIsCapturingWord] = useState(false);
  const [captureProgress, setCaptureProgress] = useState(0);

  // Gloss Buffer + Translated Sentence + Auto-Speak
  const [language, setLanguage] = useState<OutputLanguage>('en');
  const [tokens, setTokens] = useState<TranscriptToken[]>([]);
  const [lockedTone, setLockedTone] = useState<FacialExpression>('neutral');
  const [translatedSentence, setTranslatedSentence] = useState('');
  const [translatedSentenceLang, setTranslatedSentenceLang] =
    useState<OutputLanguage>('en');
  const [translationSource, setTranslationSource] = useState<
    'llm' | 'fallback' | null
  >(null);
  const [isTranslating, setIsTranslating] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [autoTranslateRemainingMs, setAutoTranslateRemainingMs] = useState<
    number | null
  >(null);

  const lastTranslatedKeyRef = useRef<string>('');
  const recentContinuousVotesRef = useRef<string[]>([]);
  const confidenceThresholdRef = useRef(confidenceThreshold);
  const autoSpeakRef = useRef(autoSpeak);
  const tokensRef = useRef(tokens);

  useEffect(() => {
    if (!handsVisible) {
      recentContinuousVotesRef.current = [];
    }
  }, [handsVisible]);

  useEffect(() => {
    recentContinuousVotesRef.current = [];
  }, [recognitionMode]);

  useEffect(() => {
    confidenceThresholdRef.current = confidenceThreshold;
  }, [confidenceThreshold]);
  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);
  useEffect(() => {
    tokensRef.current = tokens;
  }, [tokens]);

  const [customSigns, setCustomSigns] = useState<CustomSign[]>(() =>
    loadCustomSigns()
  );

  const speech = useSpeech(language);

  useEffect(() => {
    saveCustomSigns(customSigns);
  }, [customSigns]);

  const refreshBackendHealth = useCallback(async () => {
    const h = await checkBackendHealth();
    setBackendHealth(h);
  }, []);

  // Poll FastAPI backend health every 8s
  useEffect(() => {
    void refreshBackendHealth();
    const id = window.setInterval(() => {
      void refreshBackendHealth();
    }, 8000);
    return () => {
      window.clearInterval(id);
    };
  }, [refreshBackendHealth]);

  const liveExpression = telemetry.faceCue.expression;
  const effectiveTone: FacialExpression =
    liveExpression !== 'neutral' ? liveExpression : lockedTone;

  const localQuickOutput = useMemo(
    () =>
      buildLocalizedSentence(
        tokens.map((t) => t.text),
        effectiveTone,
        language
      ),
    [tokens, effectiveTone, language]
  );

  const languageRef = useRef(language);
  const liveExpressionRef = useRef(liveExpression);
  useEffect(() => {
    languageRef.current = language;
  }, [language]);
  useEffect(() => {
    liveExpressionRef.current = liveExpression;
  }, [liveExpression]);

  const appendGloss = useCallback(
    (
      word: string,
      source: TranscriptToken['source'],
      options?: { confidence?: number; emoji?: string; allowDuplicate?: boolean }
    ) => {
      const clean = word.trim();
      if (!clean) return;
      setTokens((prev) => {
        const last = prev[prev.length - 1];
        if (
          !options?.allowDuplicate &&
          last &&
          last.text.toLowerCase() === clean.toLowerCase()
        ) {
          return prev;
        }
        return [
          ...prev,
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            text: clean,
            source,
            confidence: options?.confidence,
            emoji: options?.emoji,
          },
        ];
      });
    },
    []
  );

  const handleWordPrediction = useCallback(
    (
      result: WordPredictionResult | null,
      bufferSize: number,
      isSegmentedCapture = false
    ) => {
      setWordBufferSize(bufferSize);
      if (!result) return;

      setWordPrediction(result);

      if (isSegmentedCapture) {
        recentContinuousVotesRef.current = [];
        const gate = Math.min(confidenceThresholdRef.current, 0.35);
        if (result.confidence >= gate) {
          appendGloss(result.word, 'gru', {
            confidence: result.confidence,
          });
        }
        return;
      }

      const gate = confidenceThresholdRef.current;
      const normalizedWord =
        result.confidence >= gate ? result.word.trim().toLowerCase() : '';
      const nextVotes = [...recentContinuousVotesRef.current, normalizedWord].slice(-3);
      recentContinuousVotesRef.current = nextVotes;

      if (!normalizedWord) return;

      const voteCount = nextVotes.filter((w) => w === normalizedWord).length;
      if (voteCount >= 2) {
        appendGloss(result.word, 'gru', {
          confidence: result.confidence,
        });
      }
    },
    [appendGloss]
  );

  // Spacebar shortcut for 2-second segmented ISL word capture
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (
        activeTab === 'translate' &&
        recognitionMode === 'isl-words' &&
        isCameraActive &&
        backendHealth.modelLoaded &&
        !isCapturingWord
      ) {
        e.preventDefault();
        setCaptureTriggerId((n) => n + 1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    activeTab,
    backendHealth.modelLoaded,
    isCameraActive,
    isCapturingWord,
    recognitionMode,
  ]);

  const runTranslateSentence = useCallback(
    async (glossList: string[], speakResult: boolean) => {
      const clean = glossList.map((g) => g.trim()).filter(Boolean);
      if (clean.length === 0) return;

      const currentLang = languageRef.current;
      const key = `${currentLang}:${clean.join('|').toLowerCase()}`;
      lastTranslatedKeyRef.current = key;
      setIsTranslating(true);

      try {
        const result = await translateGlossSentence(clean, currentLang);
        const alreadyLocalized = result.source === 'llm' && currentLang !== 'en';
        setTranslatedSentence(result.sentence);
        setTranslatedSentenceLang(alreadyLocalized ? currentLang : 'en');
        setTranslationSource(result.source);

        if (speakResult && result.sentence) {
          if (alreadyLocalized || currentLang === 'en') {
            speech.speak(result.sentence, {
              force: true,
              language: currentLang,
              tone: liveExpressionRef.current,
            });
          } else {
            const loc = localizeIslSentence(result.sentence, clean, currentLang);
            speech.speak(loc.displayText, {
              force: true,
              language: currentLang,
              tone: liveExpressionRef.current,
              fallbackText: loc.fallbackSpeechText,
            });
          }
        }
      } finally {
        setIsTranslating(false);
      }
    },
    [speech]
  );

  // Auto-Sentence Trigger: after 1.8s of no hands when gloss buffer is non-empty
  useEffect(() => {
    const glossWords = tokens.map((t) => t.text);
    const key = `${language}:${glossWords.join('|').toLowerCase()}`;

    if (
      activeTab !== 'translate' ||
      !isCameraActive ||
      handsVisible ||
      glossWords.length === 0 ||
      key === lastTranslatedKeyRef.current
    ) {
      setAutoTranslateRemainingMs(null);
      return;
    }

    const startedAt = performance.now();
    setAutoTranslateRemainingMs(AUTO_TRANSLATE_DELAY_MS);

    const tickId = window.setInterval(() => {
      const remaining = Math.max(
        0,
        AUTO_TRANSLATE_DELAY_MS - (performance.now() - startedAt)
      );
      setAutoTranslateRemainingMs(remaining);
    }, 100);

    const timerId = window.setTimeout(() => {
      window.clearInterval(tickId);
      setAutoTranslateRemainingMs(null);
      const latestGlosses = tokensRef.current.map((t) => t.text);
      if (latestGlosses.length > 0) {
        void runTranslateSentence(latestGlosses, autoSpeakRef.current);
      }
    }, AUTO_TRANSLATE_DELAY_MS);

    return () => {
      window.clearInterval(tickId);
      window.clearTimeout(timerId);
    };
  }, [activeTab, handsVisible, isCameraActive, runTranslateSentence, tokens]);

  const handleQuickGestureConfirmed = useCallback(
    (result: ClassificationResult) => {
      const currentTone = liveExpressionRef.current;
      const currentLang = languageRef.current;
      if (currentTone !== 'neutral') setLockedTone(currentTone);

      appendGloss(result.label, result.source, {
        confidence: result.confidence,
        emoji: result.emoji,
      });

      if (autoSpeakRef.current) {
        const { display, fallbackSpeech } = translateSingleSign(
          result.label,
          currentLang
        );
        speech.speak(display, {
          force: true,
          language: currentLang,
          tone: currentTone,
          fallbackText: fallbackSpeech,
        });
      }
    },
    [appendGloss, speech]
  );

  const handleTranslateAndSpeak = useCallback(() => {
    const glosses = tokens.map((t) => t.text);
    if (glosses.length === 0) return;

    if (recognitionMode === 'quick-signs' && language !== 'en') {
      if (localQuickOutput.localizedText) {
        setTranslatedSentence(localQuickOutput.localizedText);
        setTranslatedSentenceLang(language);
        setTranslationSource('fallback');
        speech.speak(localQuickOutput.localizedText, {
          force: true,
          language,
          tone: effectiveTone,
          fallbackText: localQuickOutput.fallbackSpeechText,
        });
      }
      return;
    }

    void runTranslateSentence(glosses, true);
  }, [
    effectiveTone,
    language,
    localQuickOutput,
    recognitionMode,
    runTranslateSentence,
    speech,
    tokens,
  ]);

  const handleRemoveToken = useCallback((id: string) => {
    setTokens((prev) => prev.filter((t) => t.id !== id));
    lastTranslatedKeyRef.current = '';
  }, []);

  const handleClear = useCallback(() => {
    setTokens([]);
    setTranslatedSentence('');
    setTranslatedSentenceLang('en');
    setTranslationSource(null);
    setLockedTone('neutral');
    lastTranslatedKeyRef.current = '';
    setAutoTranslateRemainingMs(null);
    speech.stopSpeaking();
  }, [speech]);

  const handleLoadDemoGlosses = useCallback(
    (words: string[]) => {
      lastTranslatedKeyRef.current = '';
      setTokens(
        words.map((w, idx) => ({
          id: `${Date.now()}-${idx}-${w}`,
          text: w,
          source: 'manual',
        }))
      );
      // Immediately translate so clicking any "Try Sentence" chip demonstrates full sentence + voice!
      void runTranslateSentence(words, autoSpeakRef.current);
    },
    [runTranslateSentence]
  );

  const handleAddCustomSign = useCallback((sign: CustomSign) => {
    setCustomSigns((prev) => {
      const filtered = prev.filter(
        (existing) => existing.label.toLowerCase() !== sign.label.toLowerCase()
      );
      return [sign, ...filtered];
    });
  }, []);

  const handleDeleteCustomSign = useCallback((id: string) => {
    setCustomSigns((prev) => prev.filter((s) => s.id !== id));
  }, []);

  const handleResetCustomSigns = useCallback(() => {
    setCustomSigns([]);
  }, []);

  const localizedBackendOutput = useMemo(() => {
    if (!translatedSentence) return null;
    if (language === translatedSentenceLang) {
      return {
        displayText: translatedSentence,
        fallbackSpeechText: translatedSentence,
        englishSubtext: undefined as string | undefined,
      };
    }
    const loc = localizeIslSentence(
      translatedSentence,
      tokens.map((t) => t.text),
      language
    );
    return {
      displayText: loc.displayText,
      fallbackSpeechText: loc.fallbackSpeechText,
      englishSubtext:
        language !== 'en' && loc.displayText !== translatedSentence
          ? translatedSentence
          : undefined,
    };
  }, [language, tokens, translatedSentence, translatedSentenceLang]);

  const displayedSentence =
    localizedBackendOutput?.displayText ||
    (recognitionMode === 'quick-signs' ? localQuickOutput.localizedText : '');

  const secondaryEnglish =
    localizedBackendOutput?.englishSubtext ??
    (!translatedSentence &&
    recognitionMode === 'quick-signs' &&
    language !== 'en'
      ? localQuickOutput.smoothed.english
      : undefined);

  const isLive =
    trackingStatus === 'tracking' || isCameraActive || speech.isListening;

  return (
    <div className="flex min-h-dvh flex-col bg-slate-950 text-slate-50">
      {/* Subtle Ambient Background Glow */}
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(34,211,238,0.08),_transparent_55%),radial-gradient(ellipse_at_bottom_right,_rgba(16,185,129,0.05),_transparent_50%)]" />

      {/* Clean Minimal Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/70 bg-slate-950/85 backdrop-blur-2xl">
        <div className="mx-auto flex w-full max-w-[1520px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          {/* Brand Wordmark */}
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-emerald-400 text-slate-950 shadow-lg shadow-cyan-500/20">
              <Hand className="h-5 w-5 stroke-[2.5]" />
            </div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl sm:text-2xl font-extrabold tracking-tight text-white">
                Gesture<span className="text-cyan-400">Cast</span>
              </h1>
              <span
                className={`h-2 w-2 rounded-full ${
                  trackingStatus === 'tracking'
                    ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                    : isLive
                      ? 'bg-cyan-400 animate-pulse'
                      : 'bg-slate-600'
                }`}
              />
            </div>
          </div>

          {/* 4-Tab Pill Navigation */}
          <nav
            aria-label="Studio modes"
            className="flex items-center rounded-2xl border border-slate-800/90 bg-slate-900/80 p-1"
          >
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isSelected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  title={tab.hint}
                  onClick={() => setActiveTab(tab.id)}
                  aria-current={isSelected ? 'page' : undefined}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs sm:text-sm font-bold transition cursor-pointer ${
                    isSelected
                      ? 'bg-gradient-to-r from-cyan-400 to-emerald-400 text-slate-950 shadow-sm shadow-cyan-500/25'
                      : 'text-slate-400 hover:bg-slate-800/70 hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 sm:h-4 sm:w-4" />
                  <span>{tab.label}</span>
                  {tab.id === 'teach' && customSigns.length > 0 && (
                    <span
                      className={`rounded-full px-1.5 text-[10px] font-extrabold ${
                        isSelected
                          ? 'bg-slate-950/20 text-slate-950'
                          : 'bg-fuchsia-500/25 text-fuchsia-200'
                      }`}
                    >
                      {customSigns.length}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Clean Single Camera Toggle */}
          <button
            type="button"
            onClick={() => setIsCameraActive((prev) => !prev)}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs sm:text-sm font-bold transition cursor-pointer ${
              isCameraActive
                ? 'border border-slate-700 bg-slate-900 text-slate-200 hover:border-rose-500/50 hover:bg-rose-950/40 hover:text-rose-100'
                : 'bg-gradient-to-r from-cyan-400 to-emerald-400 text-slate-950 shadow-md shadow-cyan-500/20 hover:brightness-110'
            }`}
          >
            {isCameraActive ? (
              <>
                <CameraOff className="h-4 w-4" />
                <span>Stop Camera</span>
              </>
            ) : (
              <>
                <Camera className="h-4 w-4" />
                <span>Start Camera</span>
              </>
            )}
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="relative z-10 mx-auto flex w-full max-w-[1520px] flex-1 flex-col gap-4 px-4 py-4 sm:px-6">
        {activeTab === 'translate' && (
          <TelemetryStrip
            isCameraActive={isCameraActive}
            telemetry={telemetry}
            language={language}
            onLanguageChange={setLanguage}
            hasNativeVoice={speech.hasNativeVoiceForLanguage(language)}
            backendHealth={backendHealth}
            recognitionMode={recognitionMode}
            onRecognitionModeChange={setRecognitionMode}
          />
        )}

        {activeTab === 'translate' && recognitionMode === 'quick-signs' && (
          <GestureGuide
            activeLabel={activeDetection?.label ?? null}
            customSigns={customSigns}
            language={language}
            onGoToTeach={() => setActiveTab('teach')}
          />
        )}

        {/* Persistent Vision Stage + Active Mode Panel */}
        <div
          className={
            activeTab === 'twoway'
              ? 'hidden'
              : `grid flex-1 gap-4 min-h-[400px] ${
                  activeTab === 'translate' && recognitionMode === 'quick-signs'
                    ? 'grid-cols-1'
                    : 'grid-cols-1 lg:grid-cols-12'
                }`
          }
        >
          <div
            className={`flex flex-col ${
              activeTab === 'translate' && recognitionMode === 'quick-signs'
                ? 'col-span-1'
                : activeTab === 'translate'
                  ? 'lg:col-span-8'
                  : 'lg:col-span-7'
            }`}
          >
            <WebcamStage
              mode={activeTab}
              recognitionMode={recognitionMode}
              backendModelLoaded={backendHealth.modelLoaded}
              onBackendOffline={() =>
                setBackendHealth((prev) =>
                  prev.status === 'offline'
                    ? prev
                    : { ...prev, status: 'offline', modelLoaded: false }
                )
              }
              onWordPrediction={handleWordPrediction}
              captureTriggerId={captureTriggerId}
              onCaptureStateChange={(capturing, prog) => {
                setIsCapturingWord(capturing);
                setCaptureProgress(prog);
              }}
              onHandsPresenceChange={setHandsVisible}
              customSigns={customSigns}
              latestLandmarksRef={latestLandmarksRef}
              latestHolisticFrameRef={latestHolisticFrameRef}
              isCameraActive={isCameraActive}
              onCameraActiveChange={setIsCameraActive}
              onStatusChange={setTrackingStatus}
              onTelemetryChange={setTelemetry}
              onActiveGestureChange={setActiveDetection}
              onGestureConfirmed={handleQuickGestureConfirmed}
            />
          </div>

          {activeTab === 'translate' && recognitionMode === 'isl-words' && (
            <div className="lg:col-span-4 flex flex-col">
              <WordPredictionPanel
                backendModelLoaded={backendHealth.modelLoaded}
                backendConnecting={backendHealth.status === 'connecting'}
                isCameraActive={isCameraActive}
                handsVisible={handsVisible}
                bufferSize={wordBufferSize}
                prediction={wordPrediction}
                confidenceThreshold={confidenceThreshold}
                onConfidenceThresholdChange={setConfidenceThreshold}
                autoTranslateRemainingMs={autoTranslateRemainingMs}
                isCapturingWord={isCapturingWord}
                captureProgress={captureProgress}
                onTriggerCaptureWord={() => setCaptureTriggerId((n) => n + 1)}
                vocabulary={backendHealth.classes}
                onManualAddGloss={(word) =>
                  appendGloss(word, 'manual', { allowDuplicate: true })
                }
                onLoadDemoGlosses={handleLoadDemoGlosses}
              />
            </div>
          )}

          {activeTab === 'teach' && (
            <div className="lg:col-span-5 flex flex-col">
              <TeachPanel
                isCameraActive={isCameraActive}
                backendReachable={backendHealth.status !== 'offline'}
                onRequestStartCamera={() => setIsCameraActive(true)}
                latestLandmarksRef={latestLandmarksRef}
                latestHolisticFrameRef={latestHolisticFrameRef}
                customSigns={customSigns}
                onAddCustomSign={handleAddCustomSign}
                onDeleteCustomSign={handleDeleteCustomSign}
                onResetCustomSigns={handleResetCustomSigns}
                onPreviewSpeak={(text) =>
                  speech.speak(text, { force: true, language: 'en' })
                }
                onModelTrained={() => {
                  void refreshBackendHealth();
                }}
                onGoToTranslate={(targetMode) => {
                  setRecognitionMode(targetMode);
                  setActiveTab('translate');
                }}
              />
            </div>
          )}

          {activeTab === 'practice' && (
            <div className="lg:col-span-5 flex flex-col">
              <PracticePanel
                isCameraActive={isCameraActive}
                onRequestStartCamera={() => setIsCameraActive(true)}
                latestLandmarksRef={latestLandmarksRef}
                onSuccessChime={speech.playSuccessChime}
                onSpeakWord={(word) => {
                  const { display, fallbackSpeech } = translateSingleSign(
                    word,
                    language
                  );
                  speech.speak(display, {
                    language,
                    fallbackText: fallbackSpeech,
                  });
                }}
              />
            </div>
          )}
        </div>

        {/* Full-Width Clean Two-Way Voice -> Captions Bridge */}
        {activeTab === 'twoway' && (
          <ReverseModePanel
            sttSupported={speech.sttSupported}
            isListening={speech.isListening}
            interimCaption={speech.interimCaption}
            finalCaptions={speech.finalCaptions}
            sttError={speech.sttError}
            sttLocale={speech.sttLocale}
            onSttLocaleChange={speech.setSttLocale}
            onToggleListening={speech.toggleListening}
            onClearCaptions={speech.clearCaptions}
          />
        )}

        {activeTab === 'translate' && (
          <TranscriptBar
            tokens={tokens}
            translatedSentence={displayedSentence}
            secondaryEnglish={secondaryEnglish}
            translationSource={translationSource}
            isTranslating={isTranslating}
            autoTranslateRemainingMs={autoTranslateRemainingMs}
            language={language}
            activeTone={effectiveTone}
            autoSpeak={autoSpeak}
            onToggleAutoSpeak={() => setAutoSpeak((prev) => !prev)}
            rate={speech.rate}
            onRateChange={speech.setRate}
            isSpeaking={speech.isSpeaking}
            onTranslateAndSpeak={handleTranslateAndSpeak}
            onRemoveToken={handleRemoveToken}
            onClear={handleClear}
          />
        )}
      </main>
    </div>
  );
}
