export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface BuiltInGestureInfo {
  id: string;
  label: string;
  emoji: string;
  poseHint: string;
  visualSteps: string[];
  category: 'greeting' | 'response' | 'action' | 'expression';
}

export interface ClassificationResult {
  label: string;
  confidence: number;
  source: 'builtin' | 'custom';
  emoji?: string;
  id?: string;
}

export interface PracticeEvaluation {
  score: number; // 0 to 100
  feedback: string;
  isMatched: boolean;
}

export const BUILT_IN_GESTURES: BuiltInGestureInfo[] = [
  {
    id: 'hello',
    label: 'Hello',
    emoji: '👋',
    poseHint: 'Open palm, all 5 fingers spread wide & upright',
    visualSteps: ['Extend all 5 fingers straight up', 'Spread fingers wide apart', 'Face palm toward camera'],
    category: 'greeting',
  },
  {
    id: 'thank-you',
    label: 'Thank You',
    emoji: '🫱',
    poseHint: 'Flat hand held horizontally / sideways, fingers together',
    visualSteps: ['Extend 4 fingers straight & pressed together', 'Rotate hand horizontally sideways', 'Keep hand flat and steady'],
    category: 'greeting',
  },
  {
    id: 'yes',
    label: 'Yes',
    emoji: '👍',
    poseHint: 'Thumbs up with all 4 fingers curled into a fist',
    visualSteps: ['Curl index, middle, ring & pinky tight', 'Extend thumb straight upward', 'Hold fist steady'],
    category: 'response',
  },
  {
    id: 'no',
    label: 'No',
    emoji: '🤏',
    poseHint: 'Pinch index & middle tips to thumb; ring & pinky curled',
    visualSteps: ['Curl ring and pinky fingers down', 'Touch index & middle fingertips to thumb tip', 'Hold the pinched beak steady'],
    category: 'response',
  },
  {
    id: 'help',
    label: 'Help',
    emoji: '👆',
    poseHint: 'Raise index & thumb in an "L" shape; other 3 curled',
    visualSteps: ['Point index finger straight up', 'Extend thumb outward to form an L', 'Curl middle, ring & pinky'],
    category: 'action',
  },
  {
    id: 'i-love-you',
    label: 'I Love You',
    emoji: '🤟',
    poseHint: 'Thumb, index & pinky extended; middle & ring curled',
    visualSteps: ['Extend thumb, index, and pinky fingers', 'Curl middle and ring fingers down', 'Face palm toward camera'],
    category: 'expression',
  },
  {
    id: 'please',
    label: 'Please',
    emoji: '👌',
    poseHint: 'Touch thumb & index tips; middle, ring & pinky raised',
    visualSteps: ['Pinch thumb and index tips into a circle', 'Raise middle, ring, and pinky straight up', 'Keep 3 raised fingers clear'],
    category: 'greeting',
  },
  {
    id: 'stop',
    label: 'Stop',
    emoji: '✋',
    poseHint: 'Four fingers straight up & pressed tightly together',
    visualSteps: ['Point 4 fingers straight upward', 'Press fingers tightly together (no gaps)', 'Tuck thumb against your palm'],
    category: 'action',
  },
  {
    id: 'water',
    label: 'Water',
    emoji: '💧',
    poseHint: 'ASL "W": Index, middle & ring raised; thumb & pinky curled',
    visualSteps: ['Raise index, middle, and ring fingers up', 'Curl pinky down and tuck thumb over it', 'Form a crisp "W" shape'],
    category: 'action',
  },
  {
    id: 'peace',
    label: 'Peace',
    emoji: '✌️',
    poseHint: 'Index & middle raised in a wide "V"; others curled',
    visualSteps: ['Raise index and middle fingers in a V', 'Curl ring and pinky fingers down', 'Tuck thumb over ring finger'],
    category: 'expression',
  },
];

const GESTURE_EMOJI_MAP = new Map<string, string>(
  BUILT_IN_GESTURES.map((g) => [g.label, g.emoji])
);

export function getGestureEmoji(label: string): string | undefined {
  return GESTURE_EMOJI_MAP.get(label);
}

function dist2D(a: Point3D, b: Point3D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function dist3D(a: Point3D, b: Point3D): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function jointAngleDeg(a: Point3D, b: Point3D, c: Point3D): number {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = (a.z - b.z) * 0.5;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = (c.z - b.z) * 0.5;

  const mag1 = Math.hypot(v1x, v1y, v1z);
  const mag2 = Math.hypot(v2x, v2y, v2z);
  if (mag1 < 1e-6 || mag2 < 1e-6) return 0;

  const cos = clamp((v1x * v2x + v1y * v2y + v1z * v2z) / (mag1 * mag2), -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

/** Palm size: wrist (0) to middle MCP (9) distance for distance invariance. */
export function getPalmSize(landmarks: Point3D[]): number {
  if (landmarks.length < 21) return 1;
  return Math.max(dist2D(landmarks[0], landmarks[9]), 1e-4);
}

/** Normalizes 21 landmarks relative to wrist origin & palm size into a 63D vector. */
export function normalizeLandmarks(landmarks: Point3D[]): number[] {
  const wrist = landmarks[0];
  const palmSize = Math.max(dist3D(landmarks[0], landmarks[9]), 1e-4);
  const vector = new Array<number>(63);

  for (let i = 0; i < 21; i++) {
    const lm = landmarks[i];
    vector[i * 3] = (lm.x - wrist.x) / palmSize;
    vector[i * 3 + 1] = (lm.y - wrist.y) / palmSize;
    vector[i * 3 + 2] = (lm.z - wrist.z) / palmSize;
  }

  return vector;
}

interface FingerMetric {
  extended: boolean;
  curled: boolean;
  extensionScore: number; // 0 (curled) .. 1 (straight)
  pipAngle: number;
}

interface HandFeatures {
  palm: number;
  thumbExtended: boolean;
  thumbTucked: boolean;
  thumbScore: number;
  thumbPointingUp: boolean;
  index: FingerMetric;
  middle: FingerMetric;
  ring: FingerMetric;
  pinky: FingerMetric;
  thumbIndexTipDist: number;
  thumbMiddleTipDist: number;
  indexMiddleTipDist: number;
  fingerSpreadRatio: number;
  handDx: number;
  handDy: number;
  indexTipFromWrist: number;
}

function extractHandFeatures(lm: Point3D[]): HandFeatures {
  const palm = getPalmSize(lm);
  const wrist = lm[0];

  const checkFinger = (mcp: number, pip: number, dip: number, tip: number): FingerMetric => {
    const tipDist = dist2D(wrist, lm[tip]) / palm;
    const pipDist = dist2D(wrist, lm[pip]) / palm;
    const mcpDist = dist2D(wrist, lm[mcp]) / palm;
    const pipAngle = jointAngleDeg(lm[mcp], lm[pip], lm[dip]);
    const dipAngle = jointAngleDeg(lm[pip], lm[dip], lm[tip]);

    const extended =
      tipDist > pipDist * 1.12 &&
      tipDist > mcpDist * 1.32 &&
      pipAngle > 142 &&
      dipAngle > 138;

    const curled =
      (tipDist < pipDist * 1.06 || pipAngle < 122) &&
      tipDist < mcpDist * 1.48;

    const angleNorm = clamp((pipAngle - 85) / 85, 0, 1);
    const distNorm = clamp((tipDist / Math.max(mcpDist, 0.3) - 0.95) / 0.85, 0, 1);
    const extensionScore = angleNorm * 0.55 + distNorm * 0.45;

    return { extended, curled, extensionScore, pipAngle };
  };

  const index = checkFinger(5, 6, 7, 8);
  const middle = checkFinger(9, 10, 11, 12);
  const ring = checkFinger(13, 14, 15, 16);
  const pinky = checkFinger(17, 18, 19, 20);

  const thumbToIndexMcp = dist2D(lm[4], lm[5]) / palm;
  const thumbIpToIndexMcp = dist2D(lm[3], lm[5]) / palm;
  const thumbToPinkyMcp = dist2D(lm[4], lm[17]) / palm;
  const thumbToMiddleMcp = dist2D(lm[4], lm[9]) / palm;
  const thumbAngle = jointAngleDeg(lm[2], lm[3], lm[4]);

  const thumbExtended =
    thumbAngle > 136 &&
    thumbToPinkyMcp > 1.05 &&
    thumbToIndexMcp > 0.56 &&
    thumbToIndexMcp > thumbIpToIndexMcp * 1.05;

  const thumbTucked =
    thumbToPinkyMcp < 0.98 ||
    thumbToMiddleMcp < 0.62 ||
    thumbToIndexMcp < 0.48;

  const thumbScore = clamp(
    clamp((thumbToIndexMcp - 0.42) / 0.45, 0, 1) * 0.55 +
      clamp((thumbAngle - 110) / 55, 0, 1) * 0.45,
    0,
    1
  );
  const thumbPointingUp = (lm[2].y - lm[4].y) / palm > 0.22;

  const thumbIndexTipDist = dist2D(lm[4], lm[8]) / palm;
  const thumbMiddleTipDist = dist2D(lm[4], lm[12]) / palm;
  const indexMiddleTipDist = dist2D(lm[8], lm[12]) / palm;
  const middleRingTipDist = dist2D(lm[12], lm[16]) / palm;
  const ringPinkyTipDist = dist2D(lm[16], lm[20]) / palm;
  const avgFourFingerGap = (indexMiddleTipDist + middleRingTipDist + ringPinkyTipDist) / 3;

  const avgMcpGap = Math.max(
    (dist2D(lm[5], lm[9]) + dist2D(lm[9], lm[13]) + dist2D(lm[13], lm[17])) /
      (3 * palm),
    0.15
  );
  const fingerSpreadRatio = avgFourFingerGap / avgMcpGap;

  const handDx = Math.abs(lm[12].x - lm[0].x) / palm;
  const handDy = (lm[0].y - lm[12].y) / palm;
  const indexTipFromWrist = dist2D(lm[0], lm[8]) / palm;

  return {
    palm,
    thumbExtended,
    thumbTucked,
    thumbScore,
    thumbPointingUp,
    index,
    middle,
    ring,
    pinky,
    thumbIndexTipDist,
    thumbMiddleTipDist,
    indexMiddleTipDist,
    fingerSpreadRatio,
    handDx,
    handDy,
    indexTipFromWrist,
  };
}

/**
 * Classifies a single hand's 21 landmarks into one of the 10 mutually exclusive
 * built-in gestures, normalized relative to palm size.
 */
export function classifyBuiltInGesture(landmarks: Point3D[]): ClassificationResult | null {
  if (!landmarks || landmarks.length < 21) return null;

  const f = extractHandFeatures(landmarks);
  if (f.palm < 0.03) return null;

  // 1. "I Love You" (🤟): Thumb + Index + Pinky extended; Middle + Ring curled
  if (
    f.thumbExtended &&
    f.index.extended &&
    f.middle.curled &&
    f.ring.curled &&
    f.pinky.extended
  ) {
    return {
      id: 'i-love-you',
      label: 'I Love You',
      confidence: 0.96,
      source: 'builtin',
      emoji: '🤟',
    };
  }

  // 2. "Please" (👌): Thumb & Index pinched; Middle, Ring, Pinky extended
  if (
    f.middle.extended &&
    f.ring.extended &&
    f.pinky.extended &&
    f.thumbIndexTipDist < 0.44 &&
    !f.index.extended
  ) {
    const conf = Math.min(0.98, 0.84 + (0.44 - f.thumbIndexTipDist) * 0.35);
    return {
      id: 'please',
      label: 'Please',
      confidence: conf,
      source: 'builtin',
      emoji: '👌',
    };
  }

  // 3. "Water" (💧): ASL "W" — Index + Middle + Ring extended; Pinky curled; Thumb tucked
  if (
    f.index.extended &&
    f.middle.extended &&
    f.ring.extended &&
    f.pinky.curled &&
    !f.thumbExtended
  ) {
    return {
      id: 'water',
      label: 'Water',
      confidence: 0.95,
      source: 'builtin',
      emoji: '💧',
    };
  }

  // 4. "Help" (👆): L-shape — Thumb + Index extended wide; Middle, Ring, Pinky curled
  if (
    f.thumbExtended &&
    f.index.extended &&
    f.middle.curled &&
    f.ring.curled &&
    f.pinky.curled &&
    f.thumbIndexTipDist >= 0.58
  ) {
    return {
      id: 'help',
      label: 'Help',
      confidence: 0.94,
      source: 'builtin',
      emoji: '👆',
    };
  }

  // 5. "Peace" (✌️): Index + Middle extended & spread in V; Ring + Pinky curled
  if (
    f.index.extended &&
    f.middle.extended &&
    f.ring.curled &&
    f.pinky.curled &&
    f.indexMiddleTipDist >= 0.3 &&
    f.thumbIndexTipDist > 0.5
  ) {
    const conf = Math.min(0.97, 0.85 + Math.min(f.indexMiddleTipDist - 0.3, 0.3) * 0.4);
    return {
      id: 'peace',
      label: 'Peace',
      confidence: conf,
      source: 'builtin',
      emoji: '✌️',
    };
  }

  // 6. "No" (🤏): ASL "No" — Index & Middle pinched onto Thumb; Ring + Pinky curled
  if (
    f.ring.curled &&
    f.pinky.curled &&
    !f.middle.extended &&
    f.thumbIndexTipDist < 0.42 &&
    f.thumbMiddleTipDist < 0.54 &&
    f.indexTipFromWrist > 0.82
  ) {
    const tightness = 1 - (f.thumbIndexTipDist + f.thumbMiddleTipDist);
    return {
      id: 'no',
      label: 'No',
      confidence: clamp(0.8 + tightness * 0.25, 0.8, 0.95),
      source: 'builtin',
      emoji: '🤏',
    };
  }

  // 7. "Yes" (👍): Thumbs-up — Thumb pointing up; all 4 fingers curled
  if (
    f.thumbExtended &&
    f.thumbPointingUp &&
    f.index.curled &&
    f.middle.curled &&
    f.ring.curled &&
    f.pinky.curled
  ) {
    return {
      id: 'yes',
      label: 'Yes',
      confidence: 0.96,
      source: 'builtin',
      emoji: '👍',
    };
  }

  // 8, 9, 10: Four-finger / Open-hand family — strictly separated by orientation & spread
  if (
    f.index.extended &&
    f.middle.extended &&
    f.ring.extended &&
    f.pinky.extended
  ) {
    // 8. "Thank You" (🫱): Flat hand held horizontally / sideways
    if (f.handDx > Math.abs(f.handDy) * 1.15 && f.fingerSpreadRatio < 1.45) {
      return {
        id: 'thank-you',
        label: 'Thank You',
        confidence: 0.92,
        source: 'builtin',
        emoji: '🫱',
      };
    }

    // Upright hand
    if (f.handDy > 0.9) {
      // 9. "Hello" (👋): All 5 fingers extended & visibly spread wide
      if (f.thumbExtended && f.fingerSpreadRatio >= 1.2) {
        const conf = Math.min(
          0.98,
          0.86 + Math.min(f.fingerSpreadRatio - 1.2, 0.5) * 0.24
        );
        return {
          id: 'hello',
          label: 'Hello',
          confidence: conf,
          source: 'builtin',
          emoji: '👋',
        };
      }

      // 10. "Stop" (✋): 4 fingers straight up & pressed tightly together
      if (f.fingerSpreadRatio <= 1.12 && (f.thumbTucked || !f.thumbExtended)) {
        const conf = Math.min(
          0.96,
          0.86 + Math.max(0, 1.12 - f.fingerSpreadRatio) * 0.28
        );
        return {
          id: 'stop',
          label: 'Stop',
          confidence: conf,
          source: 'builtin',
          emoji: '✋',
        };
      }
    }
  }

  return null;
}

/**
 * Real-time pose similarity scorer for Interactive Practice Mode.
 * Returns a smooth 0–100 Match % and specific posture coaching tip.
 */
export function evaluatePoseSimilarity(
  landmarks: Point3D[] | null,
  targetId: string
): PracticeEvaluation {
  if (!landmarks || landmarks.length < 21) {
    return {
      score: 0,
      feedback: 'Show your hand to the camera to begin',
      isMatched: false,
    };
  }

  const f = extractHandFeatures(landmarks);
  const exact = classifyBuiltInGesture(landmarks);
  if (exact?.id === targetId) {
    const score = Math.round(clamp(92 + (exact.confidence - 0.85) * 60, 92, 100));
    return {
      score,
      feedback: 'Perfect form! Hold steady to lock your mastery.',
      isMatched: true,
    };
  }

  const fingerMatch = (actual: number, wantExtended: boolean) =>
    wantExtended ? actual : 1 - actual;

  let rawScore = 0;
  let tip = 'Adjust your fingers to match the pose guide';

  switch (targetId) {
    case 'hello': {
      const extAvg =
        (f.thumbScore +
          f.index.extensionScore +
          f.middle.extensionScore +
          f.ring.extensionScore +
          f.pinky.extensionScore) /
        5;
      const spreadScore = clamp((f.fingerSpreadRatio - 0.9) / 0.4, 0, 1);
      const uprightScore = clamp(f.handDy / 1.3, 0, 1);
      rawScore = extAvg * 0.55 + spreadScore * 0.3 + uprightScore * 0.15;
      if (extAvg < 0.78) tip = 'Straighten all 5 fingers completely';
      else if (f.handDy < 0.9) tip = 'Hold your palm upright facing the camera';
      else if (f.fingerSpreadRatio < 1.2) tip = 'Spread your fingers wider apart';
      else if (!f.thumbExtended) tip = 'Extend your thumb outward';
      break;
    }

    case 'thank-you': {
      const extAvg =
        (f.index.extensionScore +
          f.middle.extensionScore +
          f.ring.extensionScore +
          f.pinky.extensionScore) /
        4;
      const horizRatio = f.handDx / Math.max(Math.abs(f.handDy), 0.15);
      const horizScore = clamp(horizRatio / 1.25, 0, 1);
      const tightScore = clamp((1.55 - f.fingerSpreadRatio) / 0.45, 0, 1);
      rawScore = extAvg * 0.45 + horizScore * 0.4 + tightScore * 0.15;
      if (extAvg < 0.78) tip = 'Keep all 4 fingers flat and straight';
      else if (horizRatio < 1.15) tip = 'Rotate your flat hand sideways / horizontally';
      else tip = 'Press your fingers closer together';
      break;
    }

    case 'yes': {
      const curlAvg =
        (fingerMatch(f.index.extensionScore, false) +
          fingerMatch(f.middle.extensionScore, false) +
          fingerMatch(f.ring.extensionScore, false) +
          fingerMatch(f.pinky.extensionScore, false)) /
        4;
      const upScore = f.thumbPointingUp ? 1 : 0.35;
      rawScore = curlAvg * 0.5 + f.thumbScore * 0.25 + upScore * 0.25;
      if (curlAvg < 0.75) tip = 'Curl all 4 fingers tighter into a fist';
      else if (!f.thumbPointingUp) tip = 'Point your thumb straight upward';
      else tip = 'Extend your thumb clearly above your fist';
      break;
    }

    case 'no': {
      const backCurl =
        (fingerMatch(f.ring.extensionScore, false) +
          fingerMatch(f.pinky.extensionScore, false)) /
        2;
      const pinchIdx = clamp((0.75 - f.thumbIndexTipDist) / 0.4, 0, 1);
      const pinchMid = clamp((0.85 - f.thumbMiddleTipDist) / 0.4, 0, 1);
      rawScore = backCurl * 0.35 + pinchIdx * 0.35 + pinchMid * 0.3;
      if (backCurl < 0.7) tip = 'Curl your ring and pinky fingers down';
      else if (f.thumbIndexTipDist >= 0.42 || f.thumbMiddleTipDist >= 0.54)
        tip = 'Pinch your index & middle fingertips tightly to your thumb';
      else tip = 'Extend the pinched fingers slightly forward from your palm';
      break;
    }

    case 'help': {
      const shape =
        (f.thumbScore +
          f.index.extensionScore +
          fingerMatch(f.middle.extensionScore, false) +
          fingerMatch(f.ring.extensionScore, false) +
          fingerMatch(f.pinky.extensionScore, false)) /
        5;
      const openL = clamp((f.thumbIndexTipDist - 0.3) / 0.4, 0, 1);
      rawScore = shape * 0.78 + openL * 0.22;
      if (!f.index.extended) tip = 'Point your index finger straight up';
      else if (!f.thumbExtended) tip = 'Stretch your thumb out to make an "L"';
      else tip = 'Curl your middle, ring, and pinky fingers tighter';
      break;
    }

    case 'i-love-you': {
      rawScore =
        (f.thumbScore +
          f.index.extensionScore +
          fingerMatch(f.middle.extensionScore, false) +
          fingerMatch(f.ring.extensionScore, false) +
          f.pinky.extensionScore) /
        5;
      if (!f.pinky.extended) tip = 'Raise your pinky finger straight up';
      else if (!f.index.extended) tip = 'Raise your index finger straight up';
      else if (!f.thumbExtended) tip = 'Extend your thumb outward';
      else tip = 'Curl your middle and ring fingers down toward your palm';
      break;
    }

    case 'please': {
      const upThree =
        (f.middle.extensionScore + f.ring.extensionScore + f.pinky.extensionScore) / 3;
      const pinch = clamp((0.78 - f.thumbIndexTipDist) / 0.42, 0, 1);
      rawScore = upThree * 0.55 + pinch * 0.45;
      if (f.thumbIndexTipDist >= 0.44) tip = 'Touch your thumb and index fingertips together';
      else tip = 'Keep your middle, ring, and pinky fingers straighter';
      break;
    }

    case 'stop': {
      const extFour =
        (f.index.extensionScore +
          f.middle.extensionScore +
          f.ring.extensionScore +
          f.pinky.extensionScore) /
        4;
      const tightScore = clamp((1.4 - f.fingerSpreadRatio) / 0.35, 0, 1);
      const thumbIn = f.thumbTucked || !f.thumbExtended ? 1 : 0.35;
      rawScore = extFour * 0.45 + tightScore * 0.3 + thumbIn * 0.25;
      if (extFour < 0.78) tip = 'Hold all 4 fingers straight upward';
      else if (f.fingerSpreadRatio > 1.12) tip = 'Press your 4 fingers tightly together';
      else tip = 'Tuck your thumb across or alongside your palm';
      break;
    }

    case 'water': {
      rawScore =
        (f.index.extensionScore +
          f.middle.extensionScore +
          f.ring.extensionScore +
          fingerMatch(f.pinky.extensionScore, false) +
          (f.thumbExtended ? 0.2 : 1)) /
        5;
      if (!f.index.extended || !f.middle.extended || !f.ring.extended)
        tip = 'Keep index, middle, and ring fingers straight up ("W")';
      else if (!f.pinky.curled) tip = 'Curl your pinky finger down';
      else tip = 'Tuck your thumb over your curled pinky';
      break;
    }

    case 'peace': {
      const shape =
        (f.index.extensionScore +
          f.middle.extensionScore +
          fingerMatch(f.ring.extensionScore, false) +
          fingerMatch(f.pinky.extensionScore, false)) /
        4;
      const vSpread = clamp((f.indexMiddleTipDist - 0.14) / 0.22, 0, 1);
      rawScore = shape * 0.75 + vSpread * 0.25;
      if (!f.index.extended || !f.middle.extended)
        tip = 'Straighten both your index and middle fingers';
      else if (f.indexMiddleTipDist < 0.3)
        tip = 'Spread your index and middle fingers wider into a V';
      else tip = 'Curl your ring and pinky fingers down';
      break;
    }

    default:
      rawScore = 0;
  }

  // Cap non-exact match at 89% so 90%+ is genuinely earned when the classifier recognizes it
  const score = Math.round(clamp(rawScore * 90, 5, 89));
  return {
    score,
    feedback: `${score}% Match — ${tip}`,
    isMatched: false,
  };
}
