import { type FacialExpression } from './faceCues';
import { type SmoothedSentence, smoothGlossToSentence } from './sentenceSmoother';

export type OutputLanguage = 'en' | 'hi' | 'or';

export interface LanguageOption {
  code: OutputLanguage;
  name: string;
  nativeName: string;
  speechLocale: string;
  badge: string;
}

export const LANGUAGE_OPTIONS: LanguageOption[] = [
  {
    code: 'en',
    name: 'English',
    nativeName: 'English',
    speechLocale: 'en-US',
    badge: 'EN',
  },
  {
    code: 'hi',
    name: 'Hindi',
    nativeName: 'हिन्दी',
    speechLocale: 'hi-IN',
    badge: 'हि',
  },
  {
    code: 'or',
    name: 'Odia',
    nativeName: 'ଓଡ଼ିଆ',
    speechLocale: 'or-IN',
    badge: 'ଓ',
  },
];

export interface LocalizedPhrase {
  hi: string;
  or: string;
  /** Phonetic fallback if OS lacks a regional Odia/Hindi voice pack */
  romanizedOr?: string;
}

const SIGN_TRANSLATIONS: Record<string, LocalizedPhrase> = {
  hello: { hi: 'नमस्ते', or: 'ନମସ୍କାର', romanizedOr: 'Namaskar' },
  'thank you': { hi: 'धन्यवाद', or: 'ଧନ୍ୟବାଦ', romanizedOr: 'Dhanyabad' },
  yes: { hi: 'हाँ', or: 'ହଁ', romanizedOr: 'Haan' },
  no: { hi: 'नहीं', or: 'ନା', romanizedOr: 'Naa' },
  help: { hi: 'मदद', or: 'ସାହାଯ୍ୟ', romanizedOr: 'Sahajya' },
  'i love you': {
    hi: 'मैं तुमसे प्यार करता हूँ',
    or: 'ମୁଁ ତୁମକୁ ଭଲ ପାଏ',
    romanizedOr: 'Mu tumaku bhala pae',
  },
  please: { hi: 'कृपया', or: 'ଦୟାକରି', romanizedOr: 'Dayakari' },
  stop: { hi: 'रुकिए', or: 'ରୁହନ୍ତୁ', romanizedOr: 'Ruhantu' },
  water: { hi: 'पानी', or: 'ପାଣି', romanizedOr: 'Paani' },
  peace: { hi: 'शांति', or: 'ଶାନ୍ତି', romanizedOr: 'Shanti' },
};

const PATTERN_TRANSLATIONS: Record<string, LocalizedPhrase> = {
  // Single signs (neutral / question / urgent)
  single_hello_neutral: { hi: 'नमस्ते!', or: 'ନମସ୍କାର!', romanizedOr: 'Namaskar!' },
  single_hello_question: {
    hi: 'नमस्ते, आप कैसे हैं?',
    or: 'ନମସ୍କାର, ଆପଣ କେମିତି ଅଛନ୍ତି?',
    romanizedOr: 'Namaskar, apana kemiti achhanti?',
  },
  single_hello_urgent: {
    hi: 'नमस्ते, सुनिए!',
    or: 'ନମସ୍କାର, ଶୁଣନ୍ତୁ!',
    romanizedOr: 'Namaskar, shunantu!',
  },
  single_thank_you_neutral: {
    hi: 'बहुत-बहुत धन्यवाद।',
    or: 'ବହୁତ ବହୁତ ଧନ୍ୟବାଦ।',
    romanizedOr: 'Bahut bahut dhanyabad.',
  },
  single_thank_you_question: { hi: 'धन्यवाद?', or: 'ଧନ୍ୟବାଦ?', romanizedOr: 'Dhanyabad?' },
  single_thank_you_urgent: {
    hi: 'आपका बहुत धन्यवाद!',
    or: 'ଆପଣଙ୍କୁ ବହୁତ ଧନ୍ୟବାଦ!',
    romanizedOr: 'Apananku bahut dhanyabad!',
  },
  single_yes_neutral: { hi: 'हाँ।', or: 'ହଁ।', romanizedOr: 'Haan.' },
  single_yes_question: { hi: 'हाँ, सच में?', or: 'ହଁ, ସତରେ?', romanizedOr: 'Haan, satare?' },
  single_yes_urgent: { hi: 'हाँ, बिल्कुल!', or: 'ହଁ, ନିଶ୍ଚିତ!', romanizedOr: 'Haan, nishchita!' },
  single_no_neutral: { hi: 'नहीं।', or: 'ନା।', romanizedOr: 'Naa.' },
  single_no_question: { hi: 'नहीं?', or: 'ନା?', romanizedOr: 'Naa?' },
  single_no_urgent: { hi: 'नहीं, रुकिए!', or: 'ନା, ରୁହନ୍ତୁ!', romanizedOr: 'Naa, ruhantu!' },
  single_help_neutral: {
    hi: 'मुझे मदद चाहिए।',
    or: 'ମୋତେ ସାହାଯ୍ୟ ଦରକାର।',
    romanizedOr: 'Mote sahajya darakar.',
  },
  single_help_question: {
    hi: 'क्या आप मेरी मदद कर सकते हैं?',
    or: 'ଆପଣ ମୋତେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    romanizedOr: 'Apana mote sahajya kariparibe ki?',
  },
  single_help_urgent: {
    hi: 'मदद! मुझे तुरंत सहायता चाहिए!',
    or: 'ସାହାଯ୍ୟ! ମୋତେ ତୁରନ୍ତ ସାହାଯ୍ୟ ଦରକାର!',
    romanizedOr: 'Sahajya! Mote turanta sahajya darakar!',
  },
  single_i_love_you_neutral: {
    hi: 'मैं तुमसे प्यार करता हूँ।',
    or: 'ମୁଁ ତୁମକୁ ଭଲ ପାଏ।',
    romanizedOr: 'Mu tumaku bhala pae.',
  },
  single_i_love_you_question: {
    hi: 'क्या तुम भी मुझसे प्यार करते हो?',
    or: 'ତୁମେ ବି ମୋତେ ଭଲ ପାଅ କି?',
    romanizedOr: 'Tume bi mote bhala paa ki?',
  },
  single_i_love_you_urgent: {
    hi: 'मैं तुमसे बहुत प्यार करता हूँ!',
    or: 'ମୁଁ ତୁମକୁ ବହୁତ ଭଲ ପାଏ!',
    romanizedOr: 'Mu tumaku bahut bhala pae!',
  },
  single_please_neutral: { hi: 'कृपया।', or: 'ଦୟାକରି।', romanizedOr: 'Dayakari.' },
  single_please_question: {
    hi: 'क्या आप कृपया कर सकते हैं?',
    or: 'ଦୟାକରି କରିପାରିବେ କି?',
    romanizedOr: 'Dayakari kariparibe ki?',
  },
  single_please_urgent: {
    hi: 'कृपया, अभी!',
    or: 'ଦୟାକରି, ଏବେ!',
    romanizedOr: 'Dayakari, ebe!',
  },
  single_stop_neutral: {
    hi: 'कृपया रुकिए।',
    or: 'ଦୟାକରି ରୁହନ୍ତୁ।',
    romanizedOr: 'Dayakari ruhantu.',
  },
  single_stop_question: {
    hi: 'क्या हमें रुकना चाहिए?',
    or: 'ଆମେ ରୁହିବା ଉଚିତ୍ କି?',
    romanizedOr: 'Ame ruhiba uchit ki?',
  },
  single_stop_urgent: {
    hi: 'तुरंत रुकिए!',
    or: 'ତୁରନ୍ତ ରୁହନ୍ତୁ!',
    romanizedOr: 'Turanta ruhantu!',
  },
  single_water_neutral: {
    hi: 'मुझे थोड़ा पानी चाहिए।',
    or: 'ମୋତେ ଟିକେ ପାଣି ଦରକାର।',
    romanizedOr: 'Mote tike paani darakar.',
  },
  single_water_question: {
    hi: 'क्या मुझे थोड़ा पानी मिल सकता है?',
    or: 'ମୋତେ ଟିକେ ପାଣି ମିଳିପାରିବ କି?',
    romanizedOr: 'Mote tike paani milipariba ki?',
  },
  single_water_urgent: {
    hi: 'मुझे तुरंत पानी चाहिए!',
    or: 'ମୋତେ ତୁରନ୍ତ ପାଣି ଦରକାର!',
    romanizedOr: 'Mote turanta paani darakar!',
  },
  single_peace_neutral: { hi: 'शांति।', or: 'ଶାନ୍ତି।', romanizedOr: 'Shanti.' },
  single_peace_question: {
    hi: 'क्या सब शांत है?',
    or: 'ସବୁ ଶାନ୍ତ ଅଛି କି?',
    romanizedOr: 'Sabu shanta achhi ki?',
  },
  single_peace_urgent: { hi: 'शांति!', or: 'ଶାନ୍ତି!', romanizedOr: 'Shanti!' },

  // Multi-sign smooth sentences
  help_water_neutral: {
    hi: 'कृपया मदद करें, मुझे थोड़ा पानी चाहिए।',
    or: 'ଦୟାକରି ସାହାଯ୍ୟ କରନ୍ତୁ, ମୋତେ ଟିକେ ପାଣି ଦରକାର।',
    romanizedOr: 'Dayakari sahajya karantu, mote tike paani darakar.',
  },
  help_water_question: {
    hi: 'क्या आप मुझे पानी लाने में मदद कर सकते हैं?',
    or: 'ଆପଣ ମୋତେ ପାଣି ଆଣିବାରେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    romanizedOr: 'Apana mote paani anibare sahajya kariparibe ki?',
  },
  help_water_urgent: {
    hi: 'मदद! मुझे अभी तुरंत पानी चाहिए!',
    or: 'ସାହାଯ୍ୟ! ମୋତେ ଏବେ ତୁରନ୍ତ ପାଣି ଦରକାର!',
    romanizedOr: 'Sahajya! Mote ebe turanta paani darakar!',
  },
  please_help_water_neutral: {
    hi: 'कृपया मेरी मदद करें, मुझे पानी चाहिए।',
    or: 'ଦୟାକରି ମୋତେ ସାହାଯ୍ୟ କରନ୍ତୁ, ମୋତେ ପାଣି ଦରକାର।',
    romanizedOr: 'Dayakari mote sahajya karantu, mote paani darakar.',
  },
  please_help_water_question: {
    hi: 'क्या आप कृपया मुझे पानी देने में मदद कर सकते हैं?',
    or: 'ଆପଣ ଦୟାକରି ମୋତେ ପାଣି ଦେବାରେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    romanizedOr: 'Apana dayakari mote paani debare sahajya kariparibe ki?',
  },
  please_help_water_urgent: {
    hi: 'कृपया मदद करें! मुझे तुरंत पानी चाहिए!',
    or: 'ଦୟାକରି ସାହାଯ୍ୟ କରନ୍ତୁ! ମୋତେ ତୁରନ୍ତ ପାଣି ଦରକାର!',
    romanizedOr: 'Dayakari sahajya karantu! Mote turanta paani darakar!',
  },
  please_water_neutral: {
    hi: 'कृपया मुझे थोड़ा पानी दीजिए।',
    or: 'ଦୟାକରି ମୋତେ ଟିକେ ପାଣି ଦିଅନ୍ତୁ।',
    romanizedOr: 'Dayakari mote tike paani diantu.',
  },
  please_water_question: {
    hi: 'क्या मुझे कृपया थोड़ा पानी मिल सकता है?',
    or: 'ମୋତେ ଦୟାକରି ଟିକେ ପାଣି ମିଳିପାରିବ କି?',
    romanizedOr: 'Mote dayakari tike paani milipariba ki?',
  },
  please_water_urgent: {
    hi: 'कृपया अभी पानी लाइए!',
    or: 'ଦୟାକରି ଏବେ ପାଣି ଆଣନ୍ତୁ!',
    romanizedOr: 'Dayakari ebe paani anantu!',
  },
  water_please_neutral: {
    hi: 'कृपया मुझे थोड़ा पानी दीजिए।',
    or: 'ଦୟାକରି ମୋତେ ଟିକେ ପାଣି ଦିଅନ୍ତୁ।',
    romanizedOr: 'Dayakari mote tike paani diantu.',
  },
  water_please_question: {
    hi: 'क्या मुझे कृपया पानी मिल सकता है?',
    or: 'ମୋତେ ଦୟାକରି ପାଣି ମିଳିପାରିବ କି?',
    romanizedOr: 'Mote dayakari paani milipariba ki?',
  },
  water_please_urgent: {
    hi: 'पानी, कृपया तुरंत!',
    or: 'ପାଣି, ଦୟାକରି ତୁରନ୍ତ!',
    romanizedOr: 'Paani, dayakari turanta!',
  },
  please_help_neutral: {
    hi: 'कृपया मेरी मदद करें।',
    or: 'ଦୟାକରି ମୋତେ ସାହାଯ୍ୟ କରନ୍ତୁ।',
    romanizedOr: 'Dayakari mote sahajya karantu.',
  },
  please_help_question: {
    hi: 'क्या आप कृपया मेरी मदद कर सकते हैं?',
    or: 'ଆପଣ ଦୟାକରି ମୋତେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    romanizedOr: 'Apana dayakari mote sahajya kariparibe ki?',
  },
  please_help_urgent: {
    hi: 'कृपया अभी मेरी मदद करें!',
    or: 'ଦୟାକରି ଏବେ ମୋତେ ସାହାଯ୍ୟ କରନ୍ତୁ!',
    romanizedOr: 'Dayakari ebe mote sahajya karantu!',
  },
  help_please_neutral: {
    hi: 'मुझे मदद चाहिए, कृपया।',
    or: 'ମୋତେ ସାହାଯ୍ୟ ଦରକାର, ଦୟାକରି।',
    romanizedOr: 'Mote sahajya darakar, dayakari.',
  },
  help_please_question: {
    hi: 'क्या आप मेरी मदद कर सकते हैं, कृपया?',
    or: 'ଆପଣ ମୋତେ ସାହାଯ୍ୟ କରିପାରିବେ କି, ଦୟାକରି?',
    romanizedOr: 'Apana mote sahajya kariparibe ki, dayakari?',
  },
  help_please_urgent: {
    hi: 'तुरंत मेरी मदद करें, कृपया!',
    or: 'ତୁରନ୍ତ ମୋତେ ସାହାଯ୍ୟ କରନ୍ତୁ, ଦୟାକରି!',
    romanizedOr: 'Turanta mote sahajya karantu, dayakari!',
  },
  no_thank_you_neutral: {
    hi: 'नहीं, धन्यवाद।',
    or: 'ନା, ଧନ୍ୟବାଦ।',
    romanizedOr: 'Naa, dhanyabad.',
  },
  no_thank_you_question: {
    hi: 'नहीं, धन्यवाद?',
    or: 'ନା, ଧନ୍ୟବାଦ?',
    romanizedOr: 'Naa, dhanyabad?',
  },
  no_thank_you_urgent: {
    hi: 'नहीं, धन्यवाद!',
    or: 'ନା, ଧନ୍ୟବାଦ!',
    romanizedOr: 'Naa, dhanyabad!',
  },
  yes_please_neutral: {
    hi: 'हाँ, कृपया।',
    or: 'ହଁ, ଦୟାକରି।',
    romanizedOr: 'Haan, dayakari.',
  },
  yes_please_question: {
    hi: 'हाँ, कृपया?',
    or: 'ହଁ, ଦୟାକରି?',
    romanizedOr: 'Haan, dayakari?',
  },
  yes_please_urgent: {
    hi: 'हाँ, कृपया तुरंत!',
    or: 'ହଁ, ଦୟାକରି ତୁରନ୍ତ!',
    romanizedOr: 'Haan, dayakari turanta!',
  },
  hello_thank_you_neutral: {
    hi: 'नमस्ते, आपका बहुत धन्यवाद।',
    or: 'ନମସ୍କାର, ବହୁତ ଧନ୍ୟବାଦ।',
    romanizedOr: 'Namaskar, bahut dhanyabad.',
  },
  hello_help_neutral: {
    hi: 'नमस्ते, मुझे थोड़ी मदद चाहिए।',
    or: 'ନମସ୍କାର, ମୋତେ ଟିକେ ସାହାଯ୍ୟ ଦରକାର।',
    romanizedOr: 'Namaskar, mote tike sahajya darakar.',
  },
  hello_help_question: {
    hi: 'नमस्ते, क्या आप मेरी मदद कर सकते हैं?',
    or: 'ନମସ୍କାର, ଆପଣ ମୋତେ ସାହାଯ୍ୟ କରିପାରିବେ କି?',
    romanizedOr: 'Namaskar, apana mote sahajya kariparibe ki?',
  },
  stop_please_neutral: {
    hi: 'कृपया रुकिए।',
    or: 'ଦୟାକରି ରୁହନ୍ତୁ।',
    romanizedOr: 'Dayakari ruhantu.',
  },
  please_stop_neutral: {
    hi: 'कृपया रुकिए।',
    or: 'ଦୟାକରି ରୁହନ୍ତୁ।',
    romanizedOr: 'Dayakari ruhantu.',
  },
};

export function translateSingleSign(
  label: string,
  language: OutputLanguage
): { display: string; fallbackSpeech: string } {
  if (language === 'en') {
    return { display: label, fallbackSpeech: label };
  }
  const entry = SIGN_TRANSLATIONS[label.toLowerCase()];
  if (!entry) {
    return { display: label, fallbackSpeech: label };
  }
  return {
    display: entry[language],
    fallbackSpeech: language === 'or' ? entry.romanizedOr ?? label : label,
  };
}

export interface TranslatedOutput {
  smoothed: SmoothedSentence;
  localizedText: string;
  /** Spoken fallback if OS doesn't have a native Hindi/Odia voice installed */
  fallbackSpeechText: string;
}

/**
 * Produces both the smoothed English sentence and the localized Hindi/Odia sentence,
 * plus a clean fallback speech string when a regional OS voice pack isn't installed.
 */
export function buildLocalizedSentence(
  tokens: string[],
  tone: FacialExpression,
  language: OutputLanguage
): TranslatedOutput {
  const smoothed = smoothGlossToSentence(tokens, tone);
  if (!smoothed.english) {
    return { smoothed, localizedText: '', fallbackSpeechText: '' };
  }

  if (language === 'en') {
    return {
      smoothed,
      localizedText: smoothed.english,
      fallbackSpeechText: smoothed.english,
    };
  }

  if (smoothed.patternKey && PATTERN_TRANSLATIONS[smoothed.patternKey]) {
    const match = PATTERN_TRANSLATIONS[smoothed.patternKey];
    return {
      smoothed,
      localizedText: match[language],
      fallbackSpeechText:
        language === 'or' ? match.romanizedOr ?? smoothed.english : smoothed.english,
    };
  }

  // Fallback token-by-token translation for custom combinations
  const translatedParts = tokens.map((tok) => {
    const entry = SIGN_TRANSLATIONS[tok.toLowerCase()];
    return entry ? entry[language] : tok;
  });
  const suffix = tone === 'question' ? '?' : tone === 'urgent' ? '!' : '।';
  const localizedText = `${translatedParts.join(', ')}${suffix}`;

  const romanizedParts = tokens.map((tok) => {
    const entry = SIGN_TRANSLATIONS[tok.toLowerCase()];
    if (!entry) return tok;
    return language === 'or' ? entry.romanizedOr ?? tok : tok;
  });

  return {
    smoothed,
    localizedText,
    fallbackSpeechText:
      language === 'or' ? romanizedParts.join(', ') : smoothed.english,
  };
}

