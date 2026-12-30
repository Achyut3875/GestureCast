import { type OutputLanguage } from './translations';

export interface EmergencyContact {
  id: string;
  name: string;
  relation: string;
  phone: string;
}

export interface UserProfile {
  fullName: string;
  preferredLanguage: OutputLanguage;
  emergencyContacts: EmergencyContact[];
  communicationNote: string;
  defaultConfidenceGate: number;
}

const PROFILE_STORAGE_KEY = 'gesturecast_user_profile_v1';

export const DEFAULT_COMMUNICATION_NOTE =
  'I am deaf / hard of hearing. Please speak slowly or write clearly.';

export const DEFAULT_USER_PROFILE: UserProfile = {
  fullName: '',
  preferredLanguage: 'en',
  emergencyContacts: [],
  communicationNote: DEFAULT_COMMUNICATION_NOTE,
  defaultConfidenceGate: 0.55,
};

function isValidLanguage(val: unknown): val is OutputLanguage {
  return val === 'en' || val === 'hi' || val === 'or';
}

function clampGate(val: unknown): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    return DEFAULT_USER_PROFILE.defaultConfidenceGate;
  }
  return Math.max(0.25, Math.min(0.9, Math.round(val * 20) / 20));
}

function sanitizeContacts(raw: unknown): EmergencyContact[] {
  if (!Array.isArray(raw)) return [];
  const cleaned: EmergencyContact[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const name = typeof rec.name === 'string' ? rec.name.trim() : '';
    const phone = typeof rec.phone === 'string' ? rec.phone.trim() : '';
    const relation = typeof rec.relation === 'string' ? rec.relation.trim() : '';
    if (!name && !phone) continue;
    cleaned.push({
      id:
        typeof rec.id === 'string' && rec.id.trim()
          ? rec.id
          : `contact-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name: name || 'Emergency Contact',
      relation: relation || 'Family',
      phone,
    });
  }
  return cleaned;
}

export function loadUserProfile(): UserProfile {
  if (typeof window === 'undefined') return { ...DEFAULT_USER_PROFILE };
  try {
    const raw = window.localStorage.getItem(PROFILE_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_USER_PROFILE };
    const parsed = JSON.parse(raw) as Partial<UserProfile>;
    return {
      fullName:
        typeof parsed.fullName === 'string' ? parsed.fullName.trim() : '',
      preferredLanguage: isValidLanguage(parsed.preferredLanguage)
        ? parsed.preferredLanguage
        : DEFAULT_USER_PROFILE.preferredLanguage,
      emergencyContacts: sanitizeContacts(parsed.emergencyContacts),
      communicationNote:
        typeof parsed.communicationNote === 'string' &&
        parsed.communicationNote.trim()
          ? parsed.communicationNote.trim()
          : DEFAULT_COMMUNICATION_NOTE,
      defaultConfidenceGate: clampGate(parsed.defaultConfidenceGate),
    };
  } catch {
    return { ...DEFAULT_USER_PROFILE };
  }
}

export function saveUserProfile(profile: UserProfile): void {
  if (typeof window === 'undefined') return;
  try {
    const sanitized: UserProfile = {
      fullName: profile.fullName.trim(),
      preferredLanguage: isValidLanguage(profile.preferredLanguage)
        ? profile.preferredLanguage
        : 'en',
      emergencyContacts: sanitizeContacts(profile.emergencyContacts),
      communicationNote:
        profile.communicationNote.trim() || DEFAULT_COMMUNICATION_NOTE,
      defaultConfidenceGate: clampGate(profile.defaultConfidenceGate),
    };
    window.localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(sanitized));
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

export function formatTelHref(phone: string): string {
  const cleaned = phone.replace(/[^\d+]/g, '');
  return cleaned ? `tel:${cleaned}` : '#';
}
