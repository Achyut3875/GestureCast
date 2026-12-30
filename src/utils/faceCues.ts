import { type Point3D } from './gestureClassifier';

export type FacialExpression = 'neutral' | 'question' | 'urgent';
export type HeadGesture = 'nod' | 'shake' | null;

export interface FaceCueState {
  faceDetected: boolean;
  expression: FacialExpression;
  browRaiseScore: number; // 0..1
  browFurrowScore: number; // 0..1
  headGesture: HeadGesture;
  label: string;
}

export interface BlendshapeCategoryLike {
  categoryName: string;
  score: number;
}

// Key MediaPipe FaceMesh indices for subtle visual cue rendering
export const LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107];
export const RIGHT_EYEBROW_INDICES = [336, 296, 334, 293, 300];
export const MOUTH_OUTER_INDICES = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61,
];

interface MotionSample {
  t: number;
  x: number;
  y: number;
}

/**
 * Stateful tracker for Facial Non-Manual Signals (NMS):
 * - Raised eyebrows -> Question modifier ("?" + raised vocal pitch)
 * - Furrowed brows -> Urgent modifier ("!" + urgent vocal tone)
 * - Subtle head nod / head shake -> Quick Yes / No confirmation
 */
export class FaceCueTracker {
  private motionHistory: MotionSample[] = [];
  private lastHeadGestureAt = 0;
  private smoothRaise = 0;
  private smoothFurrow = 0;

  reset(): void {
    this.motionHistory = [];
    this.smoothRaise = 0;
    this.smoothFurrow = 0;
  }

  update(
    faceLandmarks: Point3D[] | undefined,
    blendshapes: BlendshapeCategoryLike[] | undefined,
    nowMs: number
  ): FaceCueState {
    if (!faceLandmarks || faceLandmarks.length < 400) {
      this.smoothRaise *= 0.8;
      this.smoothFurrow *= 0.8;
      this.motionHistory = [];
      return {
        faceDetected: false,
        expression: 'neutral',
        browRaiseScore: 0,
        browFurrowScore: 0,
        headGesture: null,
        label: 'No Face',
      };
    }

    // 1. Extract brow raise & furrow scores (prefer calibrated MediaPipe blendshapes)
    let rawRaise = 0;
    let rawFurrow = 0;

    if (blendshapes && blendshapes.length > 0) {
      const map = new Map<string, number>();
      for (const b of blendshapes) {
        map.set(b.categoryName, b.score);
      }
      const innerUp = map.get('browInnerUp') ?? 0;
      const outerUpL = map.get('browOuterUpLeft') ?? 0;
      const outerUpR = map.get('browOuterUpRight') ?? 0;
      const downL = map.get('browDownLeft') ?? 0;
      const downR = map.get('browDownRight') ?? 0;

      rawRaise = Math.max(innerUp, (outerUpL + outerUpR) / 2);
      rawFurrow = (downL + downR) / 2;
    } else {
      // Geometric fallback using brow-to-eye ratio normalized by inter-ocular width
      const leftEyeOuter = faceLandmarks[33];
      const rightEyeOuter = faceLandmarks[263];
      const interOcular = Math.max(
        Math.hypot(rightEyeOuter.x - leftEyeOuter.x, rightEyeOuter.y - leftEyeOuter.y),
        1e-4
      );
      const leftGap = (faceLandmarks[159].y - faceLandmarks[105].y) / interOcular;
      const rightGap = (faceLandmarks[386].y - faceLandmarks[334].y) / interOcular;
      const avgGap = (leftGap + rightGap) / 2;
      rawRaise = Math.max(0, Math.min(1, (avgGap - 0.24) / 0.12));
      rawFurrow = Math.max(0, Math.min(1, (0.19 - avgGap) / 0.08));
    }

    // Exponential smoothing for clean, anti-flicker NMS signals
    this.smoothRaise = this.smoothRaise * 0.65 + rawRaise * 0.35;
    this.smoothFurrow = this.smoothFurrow * 0.65 + rawFurrow * 0.35;

    let expression: FacialExpression = 'neutral';
    let label = 'Neutral';

    if (this.smoothRaise >= 0.42 && this.smoothRaise > this.smoothFurrow + 0.08) {
      expression = 'question';
      label = 'Raised Brows (?)';
    } else if (this.smoothFurrow >= 0.4 && this.smoothFurrow > this.smoothRaise + 0.08) {
      expression = 'urgent';
      label = 'Furrowed Brows (!)';
    }

    // 2. Detect subtle head nod (Yes) or head shake (No) via nose-tip oscillation
    const headGesture = this.detectHeadMotion(faceLandmarks, nowMs);

    return {
      faceDetected: true,
      expression,
      browRaiseScore: this.smoothRaise,
      browFurrowScore: this.smoothFurrow,
      headGesture,
      label:
        headGesture === 'nod'
          ? 'Head Nod (Yes)'
          : headGesture === 'shake'
            ? 'Head Shake (No)'
            : label,
    };
  }

  private detectHeadMotion(lm: Point3D[], nowMs: number): HeadGesture {
    const nose = lm[1];
    const leftCheek = lm[234];
    const rightCheek = lm[454];
    const faceWidth = Math.max(
      Math.hypot(rightCheek.x - leftCheek.x, rightCheek.y - leftCheek.y),
      0.05
    );

    // Normalize nose coordinates by face width for camera-distance invariance
    this.motionHistory.push({
      t: nowMs,
      x: nose.x / faceWidth,
      y: nose.y / faceWidth,
    });

    // Keep last 950ms window
    const cutoff = nowMs - 950;
    while (this.motionHistory.length > 0 && this.motionHistory[0].t < cutoff) {
      this.motionHistory.shift();
    }

    // Cooldown of 1.7s between head-gesture triggers
    if (nowMs - this.lastHeadGestureAt < 1700 || this.motionHistory.length < 10) {
      return null;
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (const s of this.motionHistory) {
      if (s.x < minX) minX = s.x;
      if (s.x > maxX) maxX = s.x;
      if (s.y < minY) minY = s.y;
      if (s.y > maxY) maxY = s.y;
    }

    const rangeX = maxX - minX;
    const rangeY = maxY - minY;

    const countReversals = (values: number[], deadzone: number): number => {
      let dir = 0;
      let reversals = 0;
      let anchor = values[0];
      for (let i = 1; i < values.length; i++) {
        const diff = values[i] - anchor;
        if (Math.abs(diff) >= deadzone) {
          const nextDir = diff > 0 ? 1 : -1;
          if (dir !== 0 && nextDir !== dir) {
            reversals += 1;
          }
          dir = nextDir;
          anchor = values[i];
        }
      }
      return reversals;
    };

    const xs = this.motionHistory.map((s) => s.x);
    const ys = this.motionHistory.map((s) => s.y);

    // Vertical nod: clear Y range, 2+ direction changes, dominant over X
    if (rangeY >= 0.14 && rangeY > rangeX * 1.45) {
      const yReversals = countReversals(ys, 0.045);
      if (yReversals >= 2) {
        this.lastHeadGestureAt = nowMs;
        this.motionHistory = [];
        return 'nod';
      }
    }

    // Horizontal shake: clear X range, 2+ direction changes, dominant over Y
    if (rangeX >= 0.17 && rangeX > rangeY * 1.45) {
      const xReversals = countReversals(xs, 0.055);
      if (xReversals >= 2) {
        this.lastHeadGestureAt = nowMs;
        this.motionHistory = [];
        return 'shake';
      }
    }

    return null;
  }
}
