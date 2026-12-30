import { useState } from 'react';
import {
  AlertTriangle,
  Check,
  Edit3,
  Globe,
  MessageSquareText,
  Phone,
  Plus,
  Save,
  SlidersHorizontal,
  Trash2,
  User,
  UserPlus,
  X,
} from 'lucide-react';
import {
  DEFAULT_COMMUNICATION_NOTE,
  type EmergencyContact,
  type UserProfile,
  formatTelHref,
} from '../utils/profileStore';
import {
  LANGUAGE_OPTIONS,
  type OutputLanguage,
} from '../utils/translations';

interface ProfilePanelProps {
  profile: UserProfile;
  onSaveProfile: (next: UserProfile) => void;
  onOpenEmergency: () => void;
}

const NOTE_PRESETS = [
  'I am deaf / hard of hearing. Please speak slowly or write clearly.',
  'I use Indian Sign Language (ISL). Please face me while speaking.',
  'Non-speaking signer — please read my screen or reply using Two-Way captions.',
];

const RELATION_SUGGESTIONS = ['Mother', 'Father', 'Sibling', 'Friend', 'Guardian', 'Doctor'];

export function ProfilePanel({
  profile,
  onSaveProfile,
  onOpenEmergency,
}: ProfilePanelProps) {
  const [fullName, setFullName] = useState(profile.fullName);
  const [preferredLanguage, setPreferredLanguage] = useState<OutputLanguage>(
    profile.preferredLanguage
  );
  const [communicationNote, setCommunicationNote] = useState(
    profile.communicationNote || DEFAULT_COMMUNICATION_NOTE
  );
  const [defaultConfidenceGate, setDefaultConfidenceGate] = useState(
    profile.defaultConfidenceGate
  );
  const [contacts, setContacts] = useState<EmergencyContact[]>(
    profile.emergencyContacts
  );

  // Contact form state (add or edit)
  const [editingContactId, setEditingContactId] = useState<string | null>(null);
  const [contactName, setContactName] = useState('');
  const [contactRelation, setContactRelation] = useState('');
  const [contactPhone, setContactPhone] = useState('');
  const [contactError, setContactError] = useState<string | null>(null);

  const [savedToast, setSavedToast] = useState(false);

  const persist = (nextContacts: EmergencyContact[] = contacts) => {
    const updated: UserProfile = {
      fullName: fullName.trim(),
      preferredLanguage,
      communicationNote: communicationNote.trim() || DEFAULT_COMMUNICATION_NOTE,
      defaultConfidenceGate,
      emergencyContacts: nextContacts,
    };
    onSaveProfile(updated);
    setSavedToast(true);
    window.setTimeout(() => setSavedToast(false), 2000);
  };

  const handleSaveForm = (e: React.FormEvent) => {
    e.preventDefault();
    persist();
  };

  const resetContactForm = () => {
    setEditingContactId(null);
    setContactName('');
    setContactRelation('');
    setContactPhone('');
    setContactError(null);
  };

  const handleContactSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = contactName.trim();
    const cleanPhone = contactPhone.trim();
    const cleanRelation = contactRelation.trim() || 'Family';

    if (!cleanName || !cleanPhone) {
      setContactError('Please enter both a contact name and phone number.');
      return;
    }

    let nextContacts: EmergencyContact[];
    if (editingContactId) {
      nextContacts = contacts.map((c) =>
        c.id === editingContactId
          ? { ...c, name: cleanName, relation: cleanRelation, phone: cleanPhone }
          : c
      );
    } else {
      nextContacts = [
        ...contacts,
        {
          id: `contact-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: cleanName,
          relation: cleanRelation,
          phone: cleanPhone,
        },
      ];
    }

    setContacts(nextContacts);
    resetContactForm();
    persist(nextContacts);
  };

  const handleEditContact = (contact: EmergencyContact) => {
    setEditingContactId(contact.id);
    setContactName(contact.name);
    setContactRelation(contact.relation);
    setContactPhone(contact.phone);
    setContactError(null);
  };

  const handleDeleteContact = (id: string) => {
    const nextContacts = contacts.filter((c) => c.id !== id);
    setContacts(nextContacts);
    if (editingContactId === id) {
      resetContactForm();
    }
    persist(nextContacts);
  };

  const langMeta = LANGUAGE_OPTIONS.find((l) => l.code === preferredLanguage);

  return (
    <section
      aria-label="User Profile and Emergency Contacts"
      className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 gap-5 lg:grid-cols-12"
    >
      {/* Left: Preferences & Communication Note */}
      <form
        onSubmit={handleSaveForm}
        className="studio-card flex flex-col justify-between gap-5 rounded-2xl sm:rounded-3xl p-4 sm:p-6 lg:col-span-6"
      >
        <div className="space-y-5">
          <div className="flex items-center justify-between gap-3 border-b border-indigo-400/15 pb-4">
            <div className="flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-sky-400 to-teal-400 text-slate-950 shadow-md shadow-sky-500/25">
                <User className="h-5 w-5 stroke-[2.4]" />
              </div>
              <div>
                <h2 className="text-lg font-extrabold tracking-tight text-white">
                  Your Profile &amp; Preferences
                </h2>
                <p className="text-xs text-indigo-200/75">
                  Saved locally in this browser — no login required
                </p>
              </div>
            </div>

            {savedToast && (
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/45 bg-emerald-500/20 px-3 py-1 text-xs font-bold text-emerald-200">
                <Check className="h-3.5 w-3.5" />
                Saved
              </span>
            )}
          </div>

          {/* Full Name */}
          <div>
            <label
              htmlFor="profile-fullname"
              className="text-xs font-bold uppercase tracking-wider text-indigo-200/80"
            >
              Your Name
            </label>
            <input
              id="profile-fullname"
              type="text"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="e.g., Achyut"
              className="mt-1.5 w-full rounded-2xl border border-indigo-300/20 bg-[#0a0f24]/90 px-4 py-3 text-base sm:text-sm font-semibold text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          {/* Preferred TTS Language */}
          <div>
            <label
              htmlFor="profile-language"
              className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-indigo-200/80"
            >
              <Globe className="h-3.5 w-3.5 text-violet-300" />
              Preferred Spoken Language
            </label>
            <div className="mt-1.5 grid grid-cols-3 gap-2">
              {LANGUAGE_OPTIONS.map((opt) => {
                const selected = preferredLanguage === opt.code;
                return (
                  <button
                    key={opt.code}
                    id={opt.code === 'en' ? 'profile-language' : undefined}
                    type="button"
                    onClick={() => setPreferredLanguage(opt.code)}
                    aria-pressed={selected}
                    className={`rounded-2xl border px-3 py-2.5 text-center transition cursor-pointer ${
                      selected
                        ? 'border-cyan-300 bg-gradient-to-r from-cyan-400/25 to-violet-400/25 text-white shadow-md shadow-cyan-500/15'
                        : 'border-indigo-300/15 bg-[#0a0f24]/80 text-slate-300 hover:border-indigo-300/35 hover:text-white'
                    }`}
                  >
                    <div className="text-xs font-extrabold">{opt.name}</div>
                    <div className="text-[11px] font-semibold text-cyan-200/90">
                      {opt.nativeName}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Short Communication Note */}
          <div>
            <label
              htmlFor="profile-note"
              className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-indigo-200/80"
            >
              <MessageSquareText className="h-3.5 w-3.5 text-pink-300" />
              Communication Note (Shown on Emergency Flashcards)
            </label>
            <textarea
              id="profile-note"
              rows={3}
              value={communicationNote}
              onChange={(e) => setCommunicationNote(e.target.value)}
              placeholder={DEFAULT_COMMUNICATION_NOTE}
              className="mt-1.5 w-full resize-none rounded-2xl border border-indigo-300/20 bg-[#0a0f24]/90 px-4 py-3 text-base sm:text-sm font-medium text-white placeholder:text-slate-500 focus:border-pink-400 focus:outline-none"
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {NOTE_PRESETS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => setCommunicationNote(preset)}
                  className="rounded-full border border-indigo-300/20 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-indigo-200 transition hover:border-pink-400/50 hover:text-white cursor-pointer"
                >
                  {preset.slice(0, 34)}...
                </button>
              ))}
            </div>
          </div>

          {/* Default Confidence Gate */}
          <div className="rounded-2xl border border-indigo-300/15 bg-[#0a0f24]/80 p-4">
            <label className="block">
              <div className="flex items-center justify-between text-xs font-bold text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-amber-300" />
                  Default Sign Confidence Gate
                </span>
                <span className="font-mono text-sm font-extrabold text-amber-300">
                  {Math.round(defaultConfidenceGate * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.25}
                max={0.9}
                step={0.05}
                value={defaultConfidenceGate}
                onChange={(e) =>
                  setDefaultConfidenceGate(parseFloat(e.target.value))
                }
                aria-label="Default confidence gate"
                className="mt-2 w-full accent-amber-400 cursor-pointer"
              />
              <p className="mt-1 text-[11px] text-indigo-200/65">
                Applied automatically whenever you open GestureCast.
              </p>
            </label>
          </div>
        </div>

        <button
          type="submit"
          className="bg-cta-gradient flex w-full items-center justify-center gap-2 rounded-2xl px-5 py-3.5 text-sm font-extrabold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:brightness-110 active:scale-[0.99] cursor-pointer"
        >
          <Save className="h-4 w-4" />
          Save Preferences
        </button>
      </form>

      {/* Right: Emergency Contacts Manager + Live Preview */}
      <div className="flex flex-col gap-5 lg:col-span-6">
        {/* Contacts CRUD Card */}
        <div className="studio-card flex flex-col gap-4 rounded-2xl sm:rounded-3xl p-4 sm:p-6">
          <div className="flex items-center justify-between gap-2 border-b border-indigo-400/15 pb-3.5">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-rose-500 to-orange-400 text-white shadow-md shadow-rose-500/25">
                <UserPlus className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-base font-extrabold text-white">
                  Emergency Contacts ({contacts.length})
                </h3>
                <p className="text-xs text-indigo-200/75">
                  One-tap call buttons appear in the Emergency tab
                </p>
              </div>
            </div>
          </div>

          <form onSubmit={handleContactSubmit} className="space-y-3">
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <input
                type="text"
                value={contactName}
                onChange={(e) => setContactName(e.target.value)}
                placeholder="Contact Name (e.g., Mom)"
                aria-label="Contact name"
                className="rounded-xl border border-indigo-300/20 bg-[#0a0f24]/90 px-3.5 py-2.5 text-base sm:text-sm font-semibold text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
              <input
                type="tel"
                value={contactPhone}
                onChange={(e) => setContactPhone(e.target.value)}
                placeholder="Phone (e.g., +91 98765 43210)"
                aria-label="Contact phone"
                className="rounded-xl border border-indigo-300/20 bg-[#0a0f24]/90 px-3.5 py-2.5 text-base sm:text-sm font-semibold text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={contactRelation}
                onChange={(e) => setContactRelation(e.target.value)}
                placeholder="Relation (e.g., Mother, Friend)"
                aria-label="Contact relation"
                className="min-w-[160px] flex-1 rounded-xl border border-indigo-300/20 bg-[#0a0f24]/90 px-3.5 py-2 text-base sm:text-sm font-medium text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />

              <div className="flex items-center gap-1.5">
                {editingContactId && (
                  <button
                    type="button"
                    onClick={resetContactForm}
                    className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-bold text-slate-300 hover:text-white cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                    Cancel
                  </button>
                )}
                <button
                  type="submit"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-rose-500 to-pink-500 px-4 py-2 text-xs sm:text-sm font-extrabold text-white shadow-md shadow-rose-500/25 transition hover:brightness-110 cursor-pointer"
                >
                  {editingContactId ? (
                    <>
                      <Check className="h-4 w-4" />
                      Update
                    </>
                  ) : (
                    <>
                      <Plus className="h-4 w-4" />
                      Add Contact
                    </>
                  )}
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {RELATION_SUGGESTIONS.map((rel) => (
                <button
                  key={rel}
                  type="button"
                  onClick={() => setContactRelation(rel)}
                  className="rounded-full border border-indigo-300/15 bg-white/5 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-200/85 hover:border-rose-400/50 hover:text-white cursor-pointer"
                >
                  {rel}
                </button>
              ))}
            </div>

            {contactError && (
              <p className="text-xs font-semibold text-rose-300">{contactError}</p>
            )}
          </form>

          {/* Saved Contacts List */}
          {contacts.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-indigo-300/20 bg-[#0a0f24]/60 px-4 py-5 text-center text-xs text-indigo-200/60">
              No emergency contacts saved yet. Add your first contact above.
            </div>
          ) : (
            <ul className="space-y-2 max-h-56 overflow-y-auto pr-1">
              {contacts.map((contact) => (
                <li
                  key={contact.id}
                  className={`flex items-center justify-between gap-3 rounded-2xl border px-3.5 py-2.5 transition ${
                    editingContactId === contact.id
                      ? 'border-pink-400/60 bg-pink-500/15'
                      : 'border-indigo-300/15 bg-[#0a0f24]/85'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-extrabold text-white">
                        {contact.name}
                      </span>
                      <span className="rounded-full bg-violet-500/25 px-2 py-0.5 text-[10px] font-bold text-violet-200">
                        {contact.relation}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-cyan-300">
                      {contact.phone}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-1">
                    <a
                      href={formatTelHref(contact.phone)}
                      title={`Call ${contact.name}`}
                      className="rounded-xl border border-emerald-400/35 bg-emerald-500/15 p-2 text-emerald-200 transition hover:bg-emerald-500/30"
                    >
                      <Phone className="h-3.5 w-3.5" />
                    </a>
                    <button
                      type="button"
                      onClick={() => handleEditContact(contact)}
                      aria-label={`Edit ${contact.name}`}
                      className="rounded-xl border border-indigo-400/25 bg-indigo-500/10 p-2 text-indigo-200 transition hover:bg-indigo-500/25 cursor-pointer"
                    >
                      <Edit3 className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteContact(contact.id)}
                      aria-label={`Delete ${contact.name}`}
                      className="rounded-xl border border-rose-400/25 bg-rose-500/10 p-2 text-rose-200 transition hover:bg-rose-500/25 cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Compact Preview Card */}
        <div className="studio-card rounded-3xl border !border-rose-400/30 p-5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-extrabold uppercase tracking-wider text-rose-300">
              <AlertTriangle className="h-3.5 w-3.5" />
              Emergency Card Preview
            </span>
            <button
              type="button"
              onClick={onOpenEmergency}
              className="rounded-xl border border-rose-400/45 bg-rose-500/20 px-3 py-1 text-xs font-bold text-rose-100 transition hover:bg-rose-500/30 cursor-pointer"
            >
              Open Emergency Tab →
            </button>
          </div>

          <div className="mt-3 rounded-2xl border border-indigo-300/15 bg-[#0a0f24]/90 p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-base font-extrabold text-white">
                {fullName.trim() || 'Name not set yet'}
              </div>
              <span className="rounded-full border border-cyan-400/35 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-bold text-cyan-200">
                {langMeta?.name} ({langMeta?.nativeName}) ·{' '}
                {Math.round(defaultConfidenceGate * 100)}% Gate
              </span>
            </div>
            <p className="text-xs sm:text-sm font-medium text-indigo-100/90 leading-relaxed">
              “{communicationNote.trim() || DEFAULT_COMMUNICATION_NOTE}”
            </p>
            {contacts.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {contacts.map((c) => (
                  <span
                    key={c.id}
                    className="inline-flex items-center gap-1 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-200"
                  >
                    <Phone className="h-3 w-3" />
                    {c.name} ({c.relation})
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
