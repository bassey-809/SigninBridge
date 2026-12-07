/**
 * Turns MediaPipe landmarks into the fixed-size numbers the recogniser learns from.
 *
 * Per frame we output FEATURE_DIM (180) numbers:
 *   pose (7 points) | left hand (21) | right hand (21) | face (11 points)   x (x, y, z)
 * Everything is expressed relative to the shoulders so it does not matter where the person sits:
 *   - origin  = midpoint between the shoulders
 *   - unit    = distance between the shoulders
 * A hand or face that is not detected becomes all zeros.
 */
import { ACTIVE_WRIST_Y_MAX, BLOCKS, FACE_IDX, FEATURE_DIM, HAND_POINTS, MIN_SIGN_FRAMES, POSE_IDX, SEQ_LEN } from '../config';
import type { FeatureFrame, Landmark, RawFrame } from '../types';

const MIN_SHOULDER_SCALE = 0.05; // shoulders closer than this (in image-height units) = person too far / not found

export const zeros = (n: number): number[] => new Array<number>(n).fill(0);
export const EMPTY_FRAME = (): FeatureFrame => ({ f: zeros(FEATURE_DIM), hands: false });

/** A neutral "arms down" frame, used when the avatar is idle. */
export const REST_FRAME: number[] = (() => {
  const f = zeros(FEATURE_DIM);
  const pose: [number, number][] = [[0, -0.95], [0.5, 0], [-0.5, 0], [0.62, 1.1], [-0.62, 1.1], [0.66, 2.1], [-0.66, 2.1]];
  pose.forEach(([x, y], i) => { f[i * 3] = x; f[i * 3 + 1] = y; });
  return f;
})();

/**
 * Give each detected hand to the subject's left or right side by checking which pose wrist it is
 * closest to. (MediaPipe's own handedness label flips with mirroring, so we avoid relying on it.)
 */
export function assignHands(hands: Landmark[][], leftWrist: Landmark, rightWrist: Landmark, aspect: number): [Landmark[] | null, Landmark[] | null] {
  const valid = hands.filter((h) => h.length === HAND_POINTS);
  if (valid.length === 0) return [null, null];
  const dist = (h: Landmark[], w: Landmark) => Math.hypot((h[0].x - w.x) * aspect, h[0].y - w.y);
  if (valid.length === 1) {
    const h = valid[0];
    return dist(h, leftWrist) <= dist(h, rightWrist) ? [h, null] : [null, h];
  }
  const [a, b] = valid;
  const straight = dist(a, leftWrist) + dist(b, rightWrist);
  const swapped = dist(b, leftWrist) + dist(a, rightWrist);
  return straight <= swapped ? [a, b] : [b, a];
}

/** @param aspect video width / height. Returns null when the shoulders cannot be found. */
export function extractFeatures(raw: RawFrame, aspect: number): FeatureFrame | null {
  const pose = raw.pose;
  if (!pose || pose.length < 17) return null;
  const ls = pose[11];
  const rs = pose[12];
  const ox = (ls.x + rs.x) / 2;
  const oy = (ls.y + rs.y) / 2;
  const oz = (ls.z + rs.z) / 2;
  const scale = Math.hypot((ls.x - rs.x) * aspect, ls.y - rs.y);
  if (!(scale > MIN_SHOULDER_SCALE)) return null;

  const f: number[] = [];
  const push = (p: Landmark, zRel: number) => f.push(((p.x - ox) * aspect) / scale, (p.y - oy) / scale, (zRel * aspect) / scale);

  for (const i of POSE_IDX) push(pose[i], pose[i].z - oz);

  const [left, right] = assignHands(raw.hands, pose[15], pose[16], aspect);
  let active = false;
  for (const hand of [left, right]) {
    if (!hand) { f.push(...zeros(BLOCKS.left.len)); continue; }
    for (const p of hand) push(p, p.z); // hand z is already relative to the wrist
    if ((hand[0].y - oy) / scale < ACTIVE_WRIST_Y_MAX) active = true;
  }

  const face = raw.face;
  if (face && face.length > Math.max(...FACE_IDX)) {
    for (const i of FACE_IDX) push(face[i], face[i].z - oz);
  } else {
    f.push(...zeros(BLOCKS.face.len));
  }

  if (f.length !== FEATURE_DIM) throw new Error(`Feature vector has ${f.length} values, expected ${FEATURE_DIM}`);
  return { f, hands: active };
}

/** Keep only the part of a recording from the first to the last frame with raised hands. */
export function trimToActive(frames: FeatureFrame[]): FeatureFrame[] {
  let first = -1;
  let last = -1;
  frames.forEach((fr, i) => { if (fr.hands) { if (first < 0) first = i; last = i; } });
  return first < 0 ? [] : frames.slice(first, last + 1);
}

/** Nearest-frame resampling to exactly n frames (never blends a present hand with a missing one). */
export function resampleNearest(frames: number[][], n: number): number[][] {
  if (frames.length === 0) return [];
  if (frames.length === 1) return Array.from({ length: n }, () => frames[0].slice());
  return Array.from({ length: n }, (_, i) => frames[Math.round((i * (frames.length - 1)) / (n - 1))].slice());
}

/** Recording -> model input. Returns null when too few "signing" frames were captured. */
export function framesToSequence(frames: FeatureFrame[]): number[][] | null {
  const trimmed = trimToActive(frames);
  if (trimmed.length < MIN_SIGN_FRAMES) return null;
  return resampleNearest(trimmed.map((t) => t.f), SEQ_LEN);
}

const blockIsZero = (v: number[], start: number, len: number) => {
  for (let i = start; i < start + len; i++) if (v[i] !== 0) return false;
  return true;
};

/** Smooth playback between stored frames. A body part missing in either frame is copied, not blended. */
export function interpolateFrame(seq: number[][], pos: number): number[] {
  const n = seq.length;
  if (n === 0) return REST_FRAME;
  const p = Math.min(Math.max(pos, 0), n - 1);
  const i = Math.floor(p);
  const j = Math.min(i + 1, n - 1);
  const t = p - i;
  const a = seq[i];
  const b = seq[j];
  if (t === 0 || i === j) return a;
  const out = a.slice();
  for (const { start, len } of Object.values(BLOCKS)) {
    const za = blockIsZero(a, start, len);
    const zb = blockIsZero(b, start, len);
    for (let k = start; k < start + len; k++) {
      out[k] = za || zb ? (t < 0.5 ? a[k] : b[k]) : a[k] + (b[k] - a[k]) * t;
    }
  }
  return out;
}
