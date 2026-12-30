import { useCallback, useEffect, useRef, useState } from 'react';
import { type FacialExpression } from '../utils/faceCues';
import { LANGUAGE_OPTIONS, type OutputLanguage } from '../utils/translations';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionResultListLike {
  length: number;
  [index: number]: SpeechRecognitionResultLike;
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number;
  results: SpeechRecognitionResultListLike;
}

interface SpeechRecognitionErrorEventLike extends Event {
  error: string;
  message?: string;
}

interface SpeechRecognitionLike extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onstart: ((event: Event) => void) | null;
  onend: ((event: Event) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechRecognitionConstructor | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  };
  return win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
}

export interface SpeakOptions {
  force?: boolean;
  language?: OutputLanguage;
  tone?: FacialExpression;
  fallbackText?: string;
}

export interface UseSpeechReturn {
  ttsSupported: boolean;
  isMuted: boolean;
  setIsMuted: (muted: boolean) => void;
  toggleMute: () => void;
  rate: number;
  setRate: (rate: number) => void;
  isSpeaking: boolean;
  hasNativeVoiceForLanguage: (lang: OutputLanguage) => boolean;
  speak: (text: string, options?: SpeakOptions) => void;
  stopSpeaking: () => void;
  playSuccessChime: () => void;

  sttSupported: boolean;
  isListening: boolean;
  interimCaption: string;
  finalCaptions: string[];
  sttError: string | null;
  sttLocale: string;
  setSttLocale: (locale: string) => void;
  startListening: () => void;
  stopListening: () => void;
  toggleListening: () => void;
  clearCaptions: () => void;
}

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  return new Ctor();
}

export function useSpeech(defaultLanguage: OutputLanguage = 'en'): UseSpeechReturn {
  const ttsSupported = typeof window !== 'undefined' && 'speechSynthesis' in window;
  const sttSupported = getSpeechRecognitionCtor() !== null;

  const [isMuted, setIsMuted] = useState(false);
  const [rate, setRate] = useState(1.0);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);

  const [isListening, setIsListening] = useState(false);
  const [interimCaption, setInterimCaption] = useState('');
  const [finalCaptions, setFinalCaptions] = useState<string[]>([]);
  const [sttError, setSttError] = useState<string | null>(null);
  const [sttLocale, setSttLocale] = useState('en-US');

  const isMutedRef = useRef(isMuted);
  const rateRef = useRef(rate);
  const voicesRef = useRef<SpeechSynthesisVoice[]>(voices);
  const defaultLangRef = useRef(defaultLanguage);
  const sttLocaleRef = useRef(sttLocale);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const shouldListenRef = useRef(false);

  useEffect(() => {
    defaultLangRef.current = defaultLanguage;
  }, [defaultLanguage]);

  useEffect(() => {
    sttLocaleRef.current = sttLocale;
    if (recognitionRef.current) {
      recognitionRef.current.lang = sttLocale;
    }
  }, [sttLocale]);

  useEffect(() => {
    isMutedRef.current = isMuted;
    if (isMuted && ttsSupported) {
      window.speechSynthesis.cancel();
      setIsSpeaking(false);
    }
  }, [isMuted, ttsSupported]);

  useEffect(() => {
    rateRef.current = rate;
  }, [rate]);

  useEffect(() => {
    if (!ttsSupported) return;

    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices();
      voicesRef.current = list;
      setVoices(list);
    };

    loadVoices();
    window.speechSynthesis.addEventListener('voiceschanged', loadVoices);
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', loadVoices);
      window.speechSynthesis.cancel();
    };
  }, [ttsSupported]);

  const findVoiceForLanguage = useCallback(
    (lang: OutputLanguage, list: SpeechSynthesisVoice[]) => {
      const option = LANGUAGE_OPTIONS.find((l) => l.code === lang);
      const targetLocale = (option?.speechLocale ?? 'en-US').toLowerCase();
      const base = lang.toLowerCase();

      const exact = list.find((v) => v.lang.toLowerCase() === targetLocale);
      if (exact) return { voice: exact, isNative: true };

      const prefix = list.find((v) => v.lang.toLowerCase().startsWith(`${base}-`) || v.lang.toLowerCase() === base);
      if (prefix) return { voice: prefix, isNative: true };

      // Fallback voice: prefer Indian English / Natural English voice so phonetic pronunciation sounds clear
      const fallback =
        list.find((v) => v.lang.toLowerCase() === 'en-in') ||
        list.find((v) => /Google US English/i.test(v.name)) ||
        list.find((v) => /Natural|Neural/i.test(v.name) && v.lang.toLowerCase().startsWith('en')) ||
        list.find((v) => v.lang.toLowerCase().startsWith('en')) ||
        list[0] ||
        null;

      return { voice: fallback, isNative: lang === 'en' && Boolean(fallback) };
    },
    []
  );

  const hasNativeVoiceForLanguage = useCallback(
    (lang: OutputLanguage): boolean => {
      if (!ttsSupported) return false;
      if (lang === 'en') return true;
      return findVoiceForLanguage(lang, voices).isNative;
    },
    [findVoiceForLanguage, ttsSupported, voices]
  );

  const stopSpeaking = useCallback(() => {
    if (!ttsSupported) return;
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
  }, [ttsSupported]);

  const speak = useCallback(
    (text: string, options?: SpeakOptions) => {
      const trimmed = text.trim();
      if (!ttsSupported || !trimmed) return;
      if (isMutedRef.current && !options?.force) return;

      const lang = options?.language ?? defaultLangRef.current;
      const tone = options?.tone ?? 'neutral';
      const optionMeta = LANGUAGE_OPTIONS.find((l) => l.code === lang);
      const { voice, isNative } = findVoiceForLanguage(lang, voicesRef.current);

      const spokenText =
        !isNative && options?.fallbackText ? options.fallbackText.trim() : trimmed;

      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(spokenText);
      utterance.lang = isNative
        ? optionMeta?.speechLocale ?? 'en-US'
        : voice?.lang ?? 'en-US';

      // Modulate vocal pitch & tempo from Facial Non-Manual Signals (NMS)
      const baseRate = rateRef.current;
      if (tone === 'question') {
        utterance.pitch = 1.24;
        utterance.rate = Math.min(1.6, baseRate * 1.02);
      } else if (tone === 'urgent') {
        utterance.pitch = 1.08;
        utterance.rate = Math.min(1.65, baseRate * 1.12);
      } else {
        utterance.pitch = 1.0;
        utterance.rate = baseRate;
      }

      if (voice) {
        utterance.voice = voice;
      }

      utterance.onstart = () => setIsSpeaking(true);
      utterance.onend = () => setIsSpeaking(false);
      utterance.onerror = () => setIsSpeaking(false);

      window.speechSynthesis.speak(utterance);
    },
    [findVoiceForLanguage, ttsSupported]
  );

  const playSuccessChime = useCallback(() => {
    if (isMutedRef.current) return;
    const ctx = getAudioContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const notes = [523.25, 659.25, 783.99, 1046.5]; // C5 E5 G5 C6 pleasant arpeggio
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + idx * 0.08);
      gain.gain.setValueAtTime(0.001, now + idx * 0.08);
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.08 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.08 + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.08);
      osc.stop(now + idx * 0.08 + 0.3);
    });
    window.setTimeout(() => void ctx.close(), 900);
  }, []);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => !prev);
  }, []);

  const stopListening = useCallback(() => {
    shouldListenRef.current = false;
    setIsListening(false);
    setInterimCaption('');
    try {
      recognitionRef.current?.stop();
    } catch {
      // Ignore already-stopped errors
    }
  }, []);

  const startListening = useCallback(() => {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setSttError('Speech Recognition is not supported in this browser. Try Chrome or Edge.');
      return;
    }

    setSttError(null);
    shouldListenRef.current = true;

    if (!recognitionRef.current) {
      const rec = new Ctor();
      rec.continuous = true;
      rec.interimResults = true;
      rec.lang = sttLocaleRef.current;

      rec.onstart = () => {
        setIsListening(true);
        setSttError(null);
      };

      rec.onresult = (event: SpeechRecognitionEventLike) => {
        let interim = '';
        const newFinals: string[] = [];

        for (let i = event.resultIndex; i < event.results.length; i++) {
          const result = event.results[i];
          const transcript = result[0]?.transcript?.trim() ?? '';
          if (!transcript) continue;
          if (result.isFinal) {
            newFinals.push(transcript);
          } else {
            interim += (interim ? ' ' : '') + transcript;
          }
        }

        setInterimCaption(interim);
        if (newFinals.length > 0) {
          setFinalCaptions((prev) => [...prev.slice(-14), ...newFinals]);
        }
      };

      rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
        if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
          shouldListenRef.current = false;
          setIsListening(false);
          setSttError(
            'Microphone permission denied. Please allow microphone access in browser settings.'
          );
        } else if (event.error === 'audio-capture') {
          shouldListenRef.current = false;
          setIsListening(false);
          setSttError('No microphone detected on this device.');
        } else if (event.error !== 'no-speech' && event.error !== 'aborted') {
          setSttError(`Speech recognition issue: ${event.error}`);
        }
      };

      rec.onend = () => {
        if (shouldListenRef.current) {
          window.setTimeout(() => {
            if (!shouldListenRef.current) return;
            try {
              rec.lang = sttLocaleRef.current;
              rec.start();
            } catch {
              // Ignore if already running
            }
          }, 180);
        } else {
          setIsListening(false);
        }
      };

      recognitionRef.current = rec;
    } else {
      recognitionRef.current.lang = sttLocaleRef.current;
    }

    try {
      recognitionRef.current.start();
      setIsListening(true);
    } catch {
      setIsListening(true);
    }
  }, []);

  const toggleListening = useCallback(() => {
    if (isListening || shouldListenRef.current) {
      stopListening();
    } else {
      startListening();
    }
  }, [isListening, startListening, stopListening]);

  const clearCaptions = useCallback(() => {
    setFinalCaptions([]);
    setInterimCaption('');
  }, []);

  useEffect(() => {
    return () => {
      shouldListenRef.current = false;
      try {
        recognitionRef.current?.abort();
      } catch {
        // Ignore cleanup errors
      }
    };
  }, []);

  return {
    ttsSupported,
    isMuted,
    setIsMuted,
    toggleMute,
    rate,
    setRate,
    isSpeaking,
    hasNativeVoiceForLanguage,
    speak,
    stopSpeaking,
    playSuccessChime,
    sttSupported,
    isListening,
    interimCaption,
    finalCaptions,
    sttError,
    sttLocale,
    setSttLocale,
    startListening,
    stopListening,
    toggleListening,
    clearCaptions,
  };
}
