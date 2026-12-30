import {
  type ClassificationResult,
  type Point3D,
  normalizeLandmarks,
} from './gestureClassifier';

export interface CustomSign {
  id: string;
  label: string;
  samples: number[][];
  createdAt: number;
}

const STORAGE_KEY = 'gesturecast_custom_signs_v1';
const K_NEIGHBORS = 5;
const MAX_EUCLIDEAN_DISTANCE = 1.55;

export function loadCustomSigns(): CustomSign[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is CustomSign =>
        item &&
        typeof item.id === 'string' &&
        typeof item.label === 'string' &&
        Array.isArray(item.samples) &&
        item.samples.length > 0
    );
  } catch {
    return [];
  }
}

export function saveCustomSigns(signs: CustomSign[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(signs));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

export function createCustomSign(label: string, samples: number[][]): CustomSign {
  const cleanLabel = label.trim();
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    label: cleanLabel,
    samples,
    createdAt: Date.now(),
  };
}

function euclideanDistance(a: number[], b: number[]): number {
  let sum = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * Classifies live 21-point landmarks against user-trained custom signs
 * using distance-weighted K-Nearest Neighbors on palm-normalized vectors.
 */
export function classifyWithKNN(
  landmarks: Point3D[],
  customSigns: CustomSign[]
): ClassificationResult | null {
  if (!landmarks || landmarks.length < 21 || customSigns.length === 0) {
    return null;
  }

  const query = normalizeLandmarks(landmarks);
  const candidates: Array<{ label: string; distance: number }> = [];

  for (const sign of customSigns) {
    for (const sample of sign.samples) {
      const distance = euclideanDistance(query, sample);
      candidates.push({ label: sign.label, distance });
    }
  }

  if (candidates.length === 0) return null;

  candidates.sort((a, b) => a.distance - b.distance);

  // Reject if even the closest sample is too far from the live pose
  if (candidates[0].distance > MAX_EUCLIDEAN_DISTANCE) {
    return null;
  }

  const k = Math.min(K_NEIGHBORS, candidates.length);
  const topK = candidates.slice(0, k);

  // Distance-weighted voting among top-K neighbors within threshold
  const scoreByLabel = new Map<string, { weight: number; count: number; distSum: number }>();
  let totalWeight = 0;

  for (const neighbor of topK) {
    if (neighbor.distance > MAX_EUCLIDEAN_DISTANCE * 1.18) continue;
    const weight = 1 / (neighbor.distance + 0.08);
    totalWeight += weight;

    const current = scoreByLabel.get(neighbor.label) ?? {
      weight: 0,
      count: 0,
      distSum: 0,
    };
    current.weight += weight;
    current.count += 1;
    current.distSum += neighbor.distance;
    scoreByLabel.set(neighbor.label, current);
  }

  if (totalWeight === 0) return null;

  let bestLabel = '';
  let bestWeight = -1;
  let bestCount = 0;
  let bestAvgDist = Infinity;

  for (const [label, stats] of scoreByLabel.entries()) {
    if (stats.weight > bestWeight) {
      bestLabel = label;
      bestWeight = stats.weight;
      bestCount = stats.count;
      bestAvgDist = stats.distSum / stats.count;
    }
  }

  const voteShare = bestWeight / totalWeight;
  // Require clear consensus so random hand transitions don't misfire
  if (voteShare < 0.6 || bestCount < Math.min(2, k)) {
    return null;
  }

  const distScore = Math.max(0, 1 - bestAvgDist / (MAX_EUCLIDEAN_DISTANCE * 1.35));
  const confidence = Math.max(0.6, Math.min(0.99, distScore * 0.75 + voteShare * 0.25));

  return {
    label: bestLabel,
    confidence,
    source: 'custom',
    emoji: '✨',
  };
}
