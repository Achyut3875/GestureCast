import { type FacialExpression } from './faceCues';

export interface SmoothedSentence {
  rawGloss: string;
  english: string;
  tone: FacialExpression;
  patternKey?: string;
}

interface GrammarPattern {
  key: string;
  tokens: string[]; // lowercased gloss sequence
  neutral: string;
  question: string;
  urgent: string;
}

const GRAMMAR_PATTERNS: GrammarPattern[] = [
  {
    key: 'help_water',
    tokens: ['help', 'water'],
    neutral: 'Please help, I need some water.',
    question: 'Could you please help me get some water?',
    urgent: 'Help! I urgently need water right now!',
  },
  {
    key: 'please_help_water',
    tokens: ['please', 'help', 'water'],
    neutral: 'Please help me, I need some water.',
    question: 'Could you please help me get some water?',
    urgent: 'Please help! I need water immediately!',
  },
  {
    key: 'please_water',
    tokens: ['please', 'water'],
    neutral: 'May I please have some water.',
    question: 'May I please have some water?',
    urgent: 'Please bring me water right now!',
  },
  {
    key: 'water_please',
    tokens: ['water', 'please'],
    neutral: 'May I please have some water.',
    question: 'Could I please get some water?',
    urgent: 'Water, please — right away!',
  },
  {
    key: 'please_help',
    tokens: ['please', 'help'],
    neutral: 'Please help me.',
    question: 'Could you please help me?',
    urgent: 'Please help me right now!',
  },
  {
    key: 'help_please',
    tokens: ['help', 'please'],
    neutral: 'I need help, please.',
    question: 'Can you help me, please?',
    urgent: 'Help me immediately, please!',
  },
  {
    key: 'hello_help',
    tokens: ['hello', 'help'],
    neutral: 'Hello, I need some help.',
    question: 'Hello, could you help me?',
    urgent: 'Hello! I need urgent help!',
  },
  {
    key: 'hello_water',
    tokens: ['hello', 'water'],
    neutral: 'Hello, may I have some water.',
    question: 'Hello, could I get some water?',
    urgent: 'Hello! I urgently need water!',
  },
  {
    key: 'hello_thank_you',
    tokens: ['hello', 'thank you'],
    neutral: 'Hello, thank you very much.',
    question: 'Hello, thank you — how are you?',
    urgent: 'Hello, thank you so much!',
  },
  {
    key: 'no_thank_you',
    tokens: ['no', 'thank you'],
    neutral: 'No, thank you.',
    question: 'No, thank you?',
    urgent: 'No, thank you!',
  },
  {
    key: 'yes_please',
    tokens: ['yes', 'please'],
    neutral: 'Yes, please.',
    question: 'Yes, please?',
    urgent: 'Yes, please right away!',
  },
  {
    key: 'yes_water',
    tokens: ['yes', 'water'],
    neutral: 'Yes, I would like some water.',
    question: 'Yes, can I have some water?',
    urgent: 'Yes, I need water right now!',
  },
  {
    key: 'yes_help',
    tokens: ['yes', 'help'],
    neutral: 'Yes, I need help.',
    question: 'Yes, can you help me?',
    urgent: 'Yes, I urgently need help!',
  },
  {
    key: 'stop_please',
    tokens: ['stop', 'please'],
    neutral: 'Please stop.',
    question: 'Could you please stop?',
    urgent: 'Please stop immediately!',
  },
  {
    key: 'please_stop',
    tokens: ['please', 'stop'],
    neutral: 'Please stop.',
    question: 'Could you please stop?',
    urgent: 'Please stop immediately!',
  },
  {
    key: 'thank_you_peace',
    tokens: ['thank you', 'peace'],
    neutral: 'Thank you, wishing you peace.',
    question: 'Thank you, peace?',
    urgent: 'Thank you! Peace!',
  },
];

const SINGLE_SIGN_SMOOTH: Record<
  string,
  { key: string; neutral: string; question: string; urgent: string }
> = {
  hello: {
    key: 'single_hello',
    neutral: 'Hello!',
    question: 'Hello, how are you?',
    urgent: 'Hello, excuse me!',
  },
  'thank you': {
    key: 'single_thank_you',
    neutral: 'Thank you very much.',
    question: 'Thank you?',
    urgent: 'Thank you so much!',
  },
  yes: {
    key: 'single_yes',
    neutral: 'Yes.',
    question: 'Yes, really?',
    urgent: 'Yes, definitely!',
  },
  no: {
    key: 'single_no',
    neutral: 'No.',
    question: 'No?',
    urgent: 'No, stop!',
  },
  help: {
    key: 'single_help',
    neutral: 'I need help.',
    question: 'Can you help me?',
    urgent: 'Help! I need urgent assistance!',
  },
  'i love you': {
    key: 'single_i_love_you',
    neutral: 'I love you.',
    question: 'Do you love me too?',
    urgent: 'I love you so much!',
  },
  please: {
    key: 'single_please',
    neutral: 'Please.',
    question: 'Could you, please?',
    urgent: 'Please, right now!',
  },
  stop: {
    key: 'single_stop',
    neutral: 'Please stop.',
    question: 'Should we stop?',
    urgent: 'Stop immediately!',
  },
  water: {
    key: 'single_water',
    neutral: 'I need some water.',
    question: 'Could I have some water?',
    urgent: 'I urgently need water!',
  },
  peace: {
    key: 'single_peace',
    neutral: 'Peace.',
    question: 'Everything peaceful?',
    urgent: 'Peace!',
  },
};

function applyPunctuation(sentence: string, tone: FacialExpression): string {
  const cleaned = sentence.trim().replace(/[.!?]+$/, '');
  if (!cleaned) return '';
  if (tone === 'question') return `${cleaned}?`;
  if (tone === 'urgent') return `${cleaned}!`;
  return `${cleaned}.`;
}

/**
 * Offline smart grammar smoother: converts raw sign gloss tokens + facial NMS cues
 * (raised eyebrows = question "?", furrowed brows = urgent "!") into natural English.
 */
export function smoothGlossToSentence(
  tokens: string[],
  tone: FacialExpression = 'neutral'
): SmoothedSentence {
  const cleanTokens = tokens.map((t) => t.trim()).filter(Boolean);
  if (cleanTokens.length === 0) {
    return { rawGloss: '', english: '', tone };
  }

  const rawGloss = cleanTokens.map((t) => t.toUpperCase()).join(' · ');

  // Merge consecutive single-character fingerspelled tokens (e.g. ["H","I"] -> ["HI"])
  const mergedTokens: string[] = [];
  for (const tok of cleanTokens) {
    const isSingleLetter = /^[A-Za-z]$/.test(tok);
    const prev = mergedTokens[mergedTokens.length - 1];
    if (isSingleLetter && prev && /^[A-Z]+$/.test(prev)) {
      mergedTokens[mergedTokens.length - 1] = `${prev}${tok.toUpperCase()}`;
    } else if (isSingleLetter) {
      mergedTokens.push(tok.toUpperCase());
    } else {
      mergedTokens.push(tok);
    }
  }

  const lower = mergedTokens.map((t) => t.toLowerCase());

  // 1. Exact single-sign natural phrasing
  if (lower.length === 1) {
    const single = SINGLE_SIGN_SMOOTH[lower[0]];
    if (single) {
      return {
        rawGloss,
        english: single[tone],
        tone,
        patternKey: `${single.key}_${tone}`,
      };
    }
    return {
      rawGloss,
      english: applyPunctuation(mergedTokens[0], tone),
      tone,
    };
  }

  // 2. Exact multi-token grammar rules
  for (const pattern of GRAMMAR_PATTERNS) {
    if (
      pattern.tokens.length === lower.length &&
      pattern.tokens.every((tok, idx) => tok === lower[idx])
    ) {
      return {
        rawGloss,
        english: pattern[tone],
        tone,
        patternKey: `${pattern.key}_${tone}`,
      };
    }
  }

  // 3. Smart prefix/suffix composition (e.g., "Hello" + "Help" + "Water")
  if (lower[0] === 'hello' && lower.length >= 2) {
    const rest = smoothGlossToSentence(mergedTokens.slice(1), tone);
    const restBody = rest.english.charAt(0).toLowerCase() + rest.english.slice(1);
    return {
      rawGloss,
      english: `Hello, ${restBody}`,
      tone,
    };
  }

  // 4. General natural join with tone-aware framing
  const joined = mergedTokens
    .map((tok, i) => {
      const l = tok.toLowerCase();
      if (l === 'water' && i > 0) return 'some water';
      if (l === 'help' && i === 0) return 'I need help';
      return tok;
    })
    .join(', ');

  let natural = joined.charAt(0).toUpperCase() + joined.slice(1);
  if (tone === 'question' && !/^(Can|Could|May|Do|Is|Are|Should|Will)/i.test(natural)) {
    natural = `${natural}`;
  }

  return {
    rawGloss,
    english: applyPunctuation(natural, tone),
    tone,
  };
}
