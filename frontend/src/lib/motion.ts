/**
 * Cleans up recorded sign motion before the avatar plays it, so it moves like a person rather than
 * like a shaky webcam track:
 *
 *  - fillGaps:   a hand or the face that the tracker lost for a few frames is filled in from the frames
 *                around the gap, instead of snapping to the rest pose and back;
 *  - smoothClip: a small zero-phase Gaussian filter takes out the frame-to-frame jitter without shifting
 *                the motion in time;
 *  - sampleClip: positions between recorded frames follow a Catmull-Rom curve, so speed changes smoothly
 *                instead of jumping at every recorded frame (as straight-line blending does);
 *  - transition: the movement from the end of one sign to the start of the next, eased in and out, so
 *                signs flow into each other instead of dropping the arms between words.
 */
import { BLOCKS } from '../config';
import { interpolateFrame } from './features';

type Block = { start: number; len: number };
const ALL_BLOCKS: Block[] = Object.values(BLOCKS);
/** At the start or end of a clip a lost part is held from its nearest frame for at most this many frames. */
export const EDGE_HOLD = 4;
/** Jitter filter width in frames (standard deviation of the Gaussian). */
export const SMOOTH_SIGMA = 1.1;

const present = (f: number[], b: Block) => {
  for (let i = b.start; i < b.start + b.len; i++) if (f[i] !== 0) return true;
  return false;
};

/** Fill short tracking dropouts of each body part from the neighbouring frames. Returns new frames. */
export function fillGaps(frames: number[][]): number[][] {
  const out = frames.map((f) => f.slice());
  const n = out.length;
  for (const b of ALL_BLOCKS) {
    const has = out.map((f) => present(f, b));
    const idx = has.flatMap((h, i) => (h ? [i] : []));
    if (idx.length === 0) continue;
    for (let i = 0; i < n; i++) {
      if (has[i]) continue;
      const prev = [...idx].reverse().find((j) => j < i);
      const next = idx.find((j) => j > i);
      let src: number[] | null = null;
      if (prev !== undefined && next !== undefined) {
        const t = (i - prev) / (next - prev);
        const a = out[prev], c = out[next];
        for (let k = b.start; k < b.start + b.len; k++) out[i][k] = a[k] + (c[k] - a[k]) * t;
        continue;
      }
      if (prev !== undefined && i - prev <= EDGE_HOLD) src = out[prev];
      if (next !== undefined && next - i <= EDGE_HOLD) src = out[next];
      if (src) for (let k = b.start; k < b.start + b.len; k++) out[i][k] = src[k];
    }
  }
  return out;
}

/** Zero-phase Gaussian smoothing of every number over time, using only frames where that part is present. */
export function smoothClip(frames: number[][], sigma = SMOOTH_SIGMA): number[][] {
  const n = frames.length;
  if (n < 3 || sigma <= 0) return frames.map((f) => f.slice());
  const r = Math.ceil(sigma * 2.5);
  const w = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const out = frames.map((f) => f.slice());
  for (const b of ALL_BLOCKS) {
    const has = frames.map((f) => present(f, b));
    for (let i = 0; i < n; i++) {
      if (!has[i]) continue;
      for (let k = b.start; k < b.start + b.len; k++) {
        let sum = 0, wsum = 0;
        for (let d = -r; d <= r; d++) {
          const j = i + d;
          if (j < 0 || j >= n || !has[j]) continue;
          sum += frames[j][k] * w[d + r];
          wsum += w[d + r];
        }
        out[i][k] = sum / wsum;
      }
    }
  }
  return out;
}

/** Everything a recorded clip needs before playing. */
export const prepareClip = (frames: number[][]) => smoothClip(fillGaps(frames));

/** The pose at fractional frame `pos`, on a smooth curve through the recorded frames. */
export function sampleClip(frames: number[][], pos: number): number[] {
  const n = frames.length;
  if (n < 2) return interpolateFrame(frames, pos);
  const p = Math.min(Math.max(pos, 0), n - 1);
  const i = Math.min(Math.floor(p), n - 2);
  const t = p - i;
  const out = interpolateFrame(frames, p);
  const f0 = frames[Math.max(i - 1, 0)], f1 = frames[i], f2 = frames[i + 1], f3 = frames[Math.min(i + 2, n - 1)];
  const t2 = t * t, t3 = t2 * t;
  for (const b of ALL_BLOCKS) {
    if (![f0, f1, f2, f3].every((f) => present(f, b))) continue; // keep the plain blend near a dropout
    for (let k = b.start; k < b.start + b.len; k++) {
      out[k] = 0.5 * (2 * f1[k] + (-f0[k] + f2[k]) * t + (2 * f0[k] - 5 * f1[k] + 4 * f2[k] - f3[k]) * t2
        + (-f0[k] + 3 * f1[k] - 3 * f2[k] + f3[k]) * t3);
    }
  }
  return out;
}

/** Ease in and out (smoothstep): starts and ends at rest speed, like a real movement. */
export const ease = (t: number) => {
  const x = Math.min(Math.max(t, 0), 1);
  return x * x * (3 - 2 * x);
};

/** The pose a fraction `t` (0..1) of the way from the end of one sign to the start of the next. */
export const transition = (from: number[], to: number[], t: number) => interpolateFrame([from, to], ease(t));
