import { useEffect, useRef, useState } from 'react';
import {
  AlertOctagon,
  HeartPulse,
  MapPin,
  MessageSquareHeart,
  Phone,
  ShieldAlert,
  User,
  Volume2,
  X,
} from 'lucide-react';
import {
  DEFAULT_COMMUNICATION_NOTE,
  type UserProfile,
  formatTelHref,
} from '../utils/profileStore';
import {
  LANGUAGE_OPTIONS,
  type OutputLanguage,
} from '../utils/translations';

interface EmergencyCardDef {
  id: 'medical' | 'police' | 'communication' | 'directions';
  icon: typeof HeartPulse;
  badge: string;
  gradientClass: string;
  borderClass: string;
  flashBgClass: string;
  titles: Record<OutputLanguage, string>;
  messages: Record<OutputLanguage, string>;
  romanizedOr: string;
}

const EMERGENCY_CARDS: EmergencyCardDef[] = [
  {
    id: 'medical',
    icon: HeartPulse,
    badge: 'URGENT · HEALTH',
    gradientClass: 'from-rose-500 via-red-500 to-pink-500',
    borderClass: 'border-rose-400/60 hover:border-rose-300',
    flashBgClass:
      'bg-[radial-gradient(ellipse_at_top,_rgba(244,63,94,0.42),_rgba(24,6,16,0.98)_70%)]',
    titles: {
      en: 'Medical Emergency',
      hi: 'मेडिकल इमरजेंसी',
      or: 'ଡାକ୍ତରୀ ଜରୁରୀକାଳୀନ',
    },
    messages: {
      en: 'Medical emergency! I need a doctor or an ambulance immediately.',
      hi: 'मेडिकल इमरजेंसी! मुझे तुरंत डॉक्टर या एम्बुलेंस की जरूरत है।',
      or: 'ଡାକ୍ତରୀ ଜରୁରୀକାଳୀନ ପରିସ୍ଥିତି! ମୋତେ ତୁରନ୍ତ ଡାକ୍ତର କିମ୍ବା ଆମ୍ବୁଲାନ୍ସ ଦରକାର।',
    },
    romanizedOr:
      'Daktari jarurikalina paristhiti! Mote turanta daktara kimba ambulance darakar.',
  },
  {
    id: 'police',
    icon: ShieldAlert,
    badge: 'URGENT · SAFETY',
    gradientClass: 'from-orange-500 via-red-500 to-amber-500',
    borderClass: 'border-orange-400/60 hover:border-orange-300',
    flashBgClass:
      'bg-[radial-gradient(ellipse_at_top,_rgba(249,115,22,0.4),_rgba(26,10,8,0.98)_70%)]',
    titles: {
      en: 'Police / Unsafe',
      hi: 'पुलिस / असुरक्षित',
      or: 'ପୋଲିସ୍ / ଅସୁରକ୍ଷିତ',
    },
    messages: {
      en: 'I feel unsafe and need help. Please call the police right now.',
      hi: 'मैं असुरक्षित महसूस कर रहा हूँ और मुझे मदद चाहिए। कृपया अभी पुलिस को बुलाएं।',
      or: 'ମୁଁ ଅସୁରକ୍ଷିତ ଅନୁଭବ କରୁଛି ଏବଂ ମୋତେ ସାହାଯ୍ୟ ଦରକାର। ଦୟାକରି ଏବେ ପୋଲିସ୍‌ଙ୍କୁ ଡାକନ୍ତୁ।',
    },
    romanizedOr:
      'Mu asurakshita anubhaba karuchhi ebong mote sahajya darakar. Dayakari ebe police nku dakantu.',
  },
  {
    id: 'communication',
    icon: MessageSquareHeart,
    badge: 'ASSISTANCE',
    gradientClass: 'from-cyan-400 via-sky-500 to-indigo-500',
    borderClass: 'border-cyan-400/60 hover:border-cyan-300',
    flashBgClass:
      'bg-[radial-gradient(ellipse_at_top,_rgba(56,189,248,0.36),_rgba(7,14,32,0.98)_70%)]',
    titles: {
      en: 'Communication Help',
      hi: 'बातचीत में मदद',
      or: 'ଯୋଗାଯୋଗ ସାହାଯ୍ୟ',
    },
    messages: {
      en: 'I am deaf or hard of hearing. Please speak slowly, face me, or write clearly.',
      hi: 'मैं सुन नहीं सकता या कम सुनता हूँ। कृपया धीरे बोलें या साफ लिखकर बताएं।',
      or: 'ମୁଁ ଶୁଣିପାରେ ନାହିଁ କିମ୍ବା କମ୍ ଶୁଣେ। ଦୟାକରି ଧୀରେ କୁହନ୍ତୁ କିମ୍ବା ଲେଖି ଦେଖାନ୍ତୁ।',
    },
    romanizedOr:
      'Mu shunipare nahi kimba kam shune. Dayakari dhire kuhantu kimba lekhi dekhantu.',
  },
  {
    id: 'directions',
    icon: MapPin,
    badge: 'NAVIGATION',
    gradientClass: 'from-amber-400 via-orange-400 to-yellow-500',
    borderClass: 'border-amber-400/60 hover:border-amber-300',
    flashBgClass:
      'bg-[radial-gradient(ellipse_at_top,_rgba(251,191,36,0.34),_rgba(24,16,6,0.98)_70%)]',
    titles: {
      en: 'Lost / Need Directions',
      hi: 'रास्ता भटक गया / दिशा चाहिए',
      or: 'ରାସ୍ତା ଭୁଲିଯାଇଛି / ଦିଗ ଦରକାର',
    },
    messages: {
      en: 'I am lost and need directions. Could you please help me find my way?',
      hi: 'मैं रास्ता भटक गया हूँ और मुझे दिशा चाहिए। क्या आप मेरी मदद कर सकते हैं?',
      or: 'ମୁଁ ରାସ୍ତା ଭୁଲିଯାଇଛି ଏବଂ ମୋତେ ଦିଗ ଦରକାର। ଆପଣ ଦୟାକରି ମୋତେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    },
    romanizedOr:
      'Mu rasta bhulijaichhi ebong mote diga darakar. Apana dayakari mote sahajya kariparibe ki?',
  },
];

interface EmergencyPanelProps {
  profile: UserProfile;
  language: OutputLanguage;
  onSpeakEmergency: (text: string, lang: OutputLanguage, fallbackText: string) => void;
  onStopSpeaking: () => void;
  onOpenProfile: () => void;
}

export function EmergencyPanel({
  profile,
  language,
  onSpeakEmergency,
  onStopSpeaking,
  onOpenProfile,
}: EmergencyPanelProps) {
  const [activeCard, setActiveCard] = useState<EmergencyCardDef | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  const langMeta = LANGUAGE_OPTIONS.find((l) => l.code === language);
  const userNote = profile.communicationNote.trim() || DEFAULT_COMMUNICATION_NOTE;

  const speakCard = (card: EmergencyCardDef) => {
    const localized = card.messages[language];
    const fallback = language === 'or' ? card.romanizedOr : card.messages.en;
    onSpeakEmergency(localized, language, fallback);
  };

  const handleSelectCard = (card: EmergencyCardDef) => {
    setActiveCard(card);
    speakCard(card);
  };

  const handleCloseFlashcard = () => {
    onStopSpeaking();
    setActiveCard(null);
  };

  // Sync native <dialog> showModal() with activeCard state
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;

    if (activeCard && !dlg.open) {
      dlg.showModal();
    } else if (!activeCard && dlg.open) {
      dlg.close();
    }
  }, [activeCard]);

  return (
    <section
      aria-label="Emergency Quick Alerts and Contacts"
      className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-5"
    >
      {/* Header Banner */}
      <div className="studio-card flex flex-wrap items-center justify-between gap-3 sm:gap-4 rounded-2xl sm:rounded-3xl border !border-rose-400/35 px-4 py-3.5 sm:px-6 sm:py-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-rose-500 to-red-600 text-white shadow-lg shadow-rose-500/35">
            <AlertOctagon className="h-6 w-6 stroke-[2.3]" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-xl font-extrabold tracking-tight text-white">
                Emergency Quick Alerts
              </h2>
              <span className="rounded-full border border-rose-400/45 bg-rose-500/20 px-2.5 py-0.5 text-[11px] font-extrabold text-rose-100">
                1-Tap Flashcard + Loud Voice ({langMeta?.nativeName})
              </span>
            </div>
            <p className="mt-0.5 text-xs sm:text-sm text-indigo-100/75">
              Tap any card below to show a full-screen high-contrast message and speak it aloud immediately.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onOpenProfile}
          className="inline-flex items-center gap-2 rounded-2xl border border-sky-400/35 bg-sky-500/15 px-4 py-2 text-xs sm:text-sm font-bold text-sky-100 transition hover:bg-sky-500/25 cursor-pointer"
        >
          <User className="h-4 w-4" />
          Edit Profile &amp; Contacts
        </button>
      </div>

      {/* 4 High-Contrast One-Tap Emergency Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {EMERGENCY_CARDS.map((card) => {
          const Icon = card.icon;
          const localizedTitle = card.titles[language];
          const localizedMsg = card.messages[language];
          return (
            <button
              key={card.id}
              type="button"
              onClick={() => handleSelectCard(card)}
              className={`studio-card group relative flex flex-col justify-between overflow-hidden rounded-2xl sm:rounded-3xl border-2 p-4 sm:p-6 text-left transition-all duration-150 hover:scale-[1.01] active:scale-[0.99] cursor-pointer ${card.borderClass}`}
            >
              <div className="flex items-start justify-between gap-3 sm:gap-4">
                <div
                  className={`flex h-12 w-12 sm:h-14 sm:w-14 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br text-white shadow-lg ${card.gradientClass}`}
                >
                  <Icon className="h-6 w-6 sm:h-7 sm:w-7 stroke-[2.3]" />
                </div>
                <span className="rounded-full border border-white/15 bg-white/10 px-2.5 sm:px-3 py-1 text-[10px] font-extrabold uppercase tracking-wider text-white">
                  {card.badge}
                </span>
              </div>

              <div className="mt-4 sm:mt-5">
                <h3 className="text-xl sm:text-3xl font-extrabold tracking-tight text-white">
                  {localizedTitle}
                </h3>
                {language !== 'en' && (
                  <div className="mt-0.5 text-xs font-bold uppercase tracking-wide text-indigo-200/80">
                    {card.titles.en}
                  </div>
                )}
                <p className="mt-2.5 text-sm sm:text-base font-medium leading-relaxed text-slate-200">
                  {localizedMsg}
                </p>
              </div>

              <div className="mt-5 flex items-center justify-between border-t border-white/10 pt-3 text-xs font-extrabold text-cyan-200">
                <span className="inline-flex items-center gap-1.5">
                  <Volume2 className="h-4 w-4" />
                  Tap to Flash Full-Screen &amp; Speak Loudly
                </span>
                <span className="transition-transform group-hover:translate-x-1">
                  →
                </span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Call Emergency Contacts Strip */}
      <div className="studio-card rounded-3xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-indigo-400/15">
          <div className="flex items-center gap-2">
            <Phone className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-extrabold uppercase tracking-wider text-white">
              Call Emergency Contacts
            </h3>
          </div>
          <button
            type="button"
            onClick={onOpenProfile}
            className="text-xs font-bold text-cyan-300 hover:text-cyan-200 cursor-pointer"
          >
            Manage Contacts →
          </button>
        </div>

        {profile.emergencyContacts.length === 0 ? (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-dashed border-indigo-300/25 bg-[#0a0f24]/70 px-5 py-4">
            <p className="text-xs sm:text-sm font-medium text-indigo-100/80">
              No emergency contacts saved yet. Add family or friends in your Profile for 1-tap calling here.
            </p>
            <button
              type="button"
              onClick={onOpenProfile}
              className="bg-cta-gradient inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-extrabold text-slate-950 shadow-md transition hover:brightness-110 cursor-pointer"
            >
              <User className="h-3.5 w-3.5" />
              Set Up Profile Contacts
            </button>
          </div>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {profile.emergencyContacts.map((contact) => (
              <a
                key={contact.id}
                href={formatTelHref(contact.phone)}
                className="group flex items-center justify-between gap-3 rounded-2xl border border-emerald-400/35 bg-emerald-500/15 px-4 py-3.5 transition hover:border-emerald-300 hover:bg-emerald-500/25"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-base font-extrabold text-white">
                      {contact.name}
                    </span>
                    <span className="rounded-full bg-white/15 px-2 py-0.5 text-[10px] font-bold text-emerald-100">
                      {contact.relation}
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-xs sm:text-sm font-semibold text-emerald-200">
                    {contact.phone}
                  </div>
                </div>
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-400 text-slate-950 shadow-md transition group-hover:scale-105">
                  <Phone className="h-5 w-5" />
                </div>
              </a>
            ))}
          </div>
        )}
      </div>

      {/* Giant Full-Screen Flashcard Native Dialog */}
      <dialog
        ref={dialogRef}
        onCancel={(e) => {
          e.preventDefault();
          handleCloseFlashcard();
        }}
        className="m-0 h-dvh max-h-none w-screen max-w-none bg-transparent p-0 text-white"
      >
        {activeCard && (
          <div
            className={`safe-pt safe-pb flex min-h-full w-full flex-col justify-between overflow-y-auto p-5 sm:p-10 ${activeCard.flashBgClass}`}
          >
            {/* Top Bar */}
            <div className="mx-auto flex w-full max-w-5xl items-center justify-between gap-3">
              <div className="inline-flex items-center gap-2 rounded-full border border-white/25 bg-black/35 px-3.5 py-1.5 sm:px-4 sm:py-2 text-xs sm:text-sm font-extrabold uppercase tracking-widest text-white">
                <activeCard.icon className="h-4 w-4 sm:h-5 sm:w-5" />
                <span>{activeCard.titles[language]}</span>
              </div>

              <button
                type="button"
                onClick={handleCloseFlashcard}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl border border-white/30 bg-black/45 px-4 py-2 text-sm font-extrabold text-white transition hover:bg-white/20 cursor-pointer"
              >
                <X className="h-5 w-5" />
                Close
              </button>
            </div>

            {/* Giant Readable Emergency Message */}
            <div className="mx-auto my-auto flex w-full max-w-5xl flex-col items-center text-center py-6">
              <h2 className="text-3xl sm:text-6xl md:text-7xl font-black tracking-tight text-white leading-[1.12] drop-shadow-md">
                {activeCard.messages[language]}
              </h2>

              {language !== 'en' && (
                <p className="mt-3 sm:mt-4 max-w-3xl text-lg sm:text-2xl font-bold text-white/85">
                  {activeCard.messages.en}
                </p>
              )}

              {/* User Name & Communication Note Box */}
              <div className="mt-6 sm:mt-8 w-full max-w-3xl rounded-2xl sm:rounded-3xl border-2 border-white/25 bg-black/45 px-5 py-4 sm:px-6 sm:py-5 text-left backdrop-blur-xl">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-extrabold uppercase tracking-widest text-amber-300">
                    From Signer
                  </span>
                  {profile.fullName && (
                    <span className="text-lg sm:text-xl font-extrabold text-white">
                      {profile.fullName}
                    </span>
                  )}
                </div>
                <p className="mt-2 text-base sm:text-xl font-semibold text-white/95 leading-snug">
                  {userNote}
                </p>
              </div>
            </div>

            {/* Bottom Loud Replay + Quick Call Strip */}
            <div className="mx-auto flex w-full max-w-5xl flex-wrap items-center justify-between gap-3 border-t border-white/20 pt-5">
              <button
                type="button"
                onClick={() => speakCard(activeCard)}
                className="inline-flex items-center gap-2.5 rounded-2xl bg-white px-6 py-4 text-base sm:text-lg font-black text-slate-950 shadow-xl transition hover:bg-amber-200 cursor-pointer"
              >
                <Volume2 className="h-5 w-5" />
                Speak Again Loudly
              </button>

              {profile.emergencyContacts.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  {profile.emergencyContacts.slice(0, 3).map((contact) => (
                    <a
                      key={contact.id}
                      href={formatTelHref(contact.phone)}
                      className="inline-flex items-center gap-2 rounded-2xl border-2 border-emerald-300 bg-emerald-500 px-5 py-3.5 text-sm sm:text-base font-extrabold text-slate-950 shadow-lg transition hover:bg-emerald-400"
                    >
                      <Phone className="h-4 w-4" />
                      Call {contact.name}
                    </a>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </dialog>
    </section>
  );
}
