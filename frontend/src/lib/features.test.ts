import { describe, expect, it } from 'vitest';
import { FEATURE_DIM, SEQ_LEN } from '../config';
import type { FeatureFrame, Landmark, RawFrame } from '../types';
import { assignHands, extractFeatures, framesToSequence, interpolateFrame, resampleNearest, trimToActive } from './features';
import { SignSegmenter } from './segmenter';

const lm = (x: number, y: number, z = 0): Landmark => ({ x, y, z });

/** A person facing the camera: shoulders at x=0.4/0.6, y=0.5 (so shoulder width = 0.2). */
function makePose(): Landmark[] {
  const pose = Array.from({ length: 33 }, () => lm(0.5, 0.5));
  pose[0] = lm(0.5, 0.3);
  pose[11] = lm(0.6, 0.5); pose[12] = lm(0.4, 0.5);
  pose[15] = lm(0.65, 0.35); pose[16] = lm(0.35, 0.8);
  return pose;
}
const makeHand = (wristX: number, wristY: number): Landmark[] => Array.from({ length: 21 }, (_, i) => lm(wristX + i * 0.001, wristY));
const frame = (hands: boolean): FeatureFrame => ({ f: new Array<number>(FEATURE_DIM).fill(hands ? 1 : 0), hands });

describe('extractFeatures', () => {
  it('returns FEATURE_DIM numbers', () => {
    const out = extractFeatures({ pose: makePose(), hands: [], face: null }, 1);
    expect(out).not.toBeNull();
    expect(out!.f).toHaveLength(FEATURE_DIM);
    expect(out!.hands).toBe(false);
  });

  it('is invariant to position and scale of the person', () => {
    const a = makePose();
    const b = a.map((p) => lm(p.x * 0.5 + 0.1, p.y * 0.5 + 0.2, p.z));
    const fa = extractFeatures({ pose: a, hands: [], face: null }, 1)!.f;
    const fb = extractFeatures({ pose: b, hands: [], face: null }, 1)!.f;
    // x and y match after normalisation (z is not scaled in this synthetic test, so compare x,y only)
    for (let i = 0; i < 21; i += 3) {
      expect(fa[i]).toBeCloseTo(fb[i], 5);
      expect(fa[i + 1]).toBeCloseTo(fb[i + 1], 5);
    }
  });

  it('puts the shoulders at x = +/-0.5 and y = 0', () => {
    const f = extractFeatures({ pose: makePose(), hands: [], face: null }, 1)!.f;
    expect(f[3]).toBeCloseTo(0.5, 5);   // pose slot 1 = left shoulder
    expect(f[6]).toBeCloseTo(-0.5, 5);  // pose slot 2 = right shoulder
    expect(f[4]).toBeCloseTo(0, 5);
  });

  it('flags raised hands and zero-fills missing hands', () => {
    const raised = extractFeatures({ pose: makePose(), hands: [makeHand(0.65, 0.35)], face: null }, 1)!;
    expect(raised.hands).toBe(true);
    const lowered = extractFeatures({ pose: makePose(), hands: [makeHand(0.65, 0.9)], face: null }, 1)!;
    expect(lowered.hands).toBe(false); // wrist far below the shoulders = resting
    const none = extractFeatures({ pose: makePose(), hands: [], face: null }, 1)!;
    expect(none.f.slice(21, 147).every((v) => v === 0)).toBe(true);
  });

  it('returns null when the body is not found or too small', () => {
    expect(extractFeatures({ pose: null, hands: [], face: null }, 1)).toBeNull();
    const tiny = makePose().map((p) => lm(0.5 + (p.x - 0.5) * 0.1, 0.5 + (p.y - 0.5) * 0.1));
    expect(extractFeatures({ pose: tiny, hands: [], face: null }, 1)).toBeNull();
  });
});

describe('assignHands', () => {
  it('gives each hand to the nearest pose wrist, whatever order they come in', () => {
    const pose = makePose();
    const nearLeft = makeHand(0.65, 0.35);
    const nearRight = makeHand(0.35, 0.8);
    const [l1, r1] = assignHands([nearLeft, nearRight], pose[15], pose[16], 1);
    const [l2, r2] = assignHands([nearRight, nearLeft], pose[15], pose[16], 1);
    expect(l1).toBe(nearLeft); expect(r1).toBe(nearRight);
    expect(l2).toBe(nearLeft); expect(r2).toBe(nearRight);
  });
  it('handles a single hand', () => {
    const pose = makePose();
    const [l, r] = assignHands([makeHand(0.35, 0.8)], pose[15], pose[16], 1);
    expect(l).toBeNull(); expect(r).not.toBeNull();
  });
});

describe('sequence helpers', () => {
  it('trimToActive keeps first..last raised-hand frame', () => {
    const frames = [frame(false), frame(false), frame(true), frame(false), frame(true), frame(false)];
    expect(trimToActive(frames)).toHaveLength(3);
    expect(trimToActive([frame(false)])).toEqual([]);
  });

  it('resampleNearest always returns n frames', () => {
    const src = Array.from({ length: 7 }, (_, i) => [i]);
    const out = resampleNearest(src, SEQ_LEN);
    expect(out).toHaveLength(SEQ_LEN);
    expect(out[0]).toEqual([0]);
    expect(out[SEQ_LEN - 1]).toEqual([6]);
    expect(resampleNearest([[5]], 4)).toEqual([[5], [5], [5], [5]]);
  });

  it('framesToSequence needs enough active frames', () => {
    expect(framesToSequence(Array.from({ length: 3 }, () => frame(true)))).toBeNull();
    const seq = framesToSequence(Array.from({ length: 20 }, () => frame(true)));
    expect(seq).toHaveLength(SEQ_LEN);
    expect(seq![0]).toHaveLength(FEATURE_DIM);
  });

  it('interpolateFrame blends present parts and copies missing ones', () => {
    const a = new Array<number>(FEATURE_DIM).fill(0);
    const b = new Array<number>(FEATURE_DIM).fill(0);
    a[3] = 1; b[3] = 1;           // make the pose block non-zero (= present) in both frames
    a[0] = 0; b[0] = 10;          // pose values differ -> blended
    b[30] = 4;                    // left hand present only in b -> copied (no ghost halfway)
    const mid = interpolateFrame([a, b], 0.25);
    expect(mid[0]).toBeCloseTo(2.5, 5);
    expect(mid[30]).toBe(0);
    expect(interpolateFrame([a, b], 0.75)[30]).toBe(4);
  });
});

describe('SignSegmenter', () => {
  it('emits one segment after the hands go down', () => {
    const seg = new SignSegmenter(3, 100);
    expect(seg.push(frame(false))).toBeNull();
    expect(seg.isActive).toBe(false);
    for (let i = 0; i < 5; i++) expect(seg.push(frame(true))).toBeNull();
    expect(seg.isActive).toBe(true);
    expect(seg.push(frame(false))).toBeNull();
    expect(seg.push(null)).toBeNull();
    const out = seg.push(frame(false));
    expect(out).not.toBeNull();
    expect(trimToActive(out!)).toHaveLength(5);
    expect(seg.isActive).toBe(false);
  });

  it('cuts very long signs', () => {
    const seg = new SignSegmenter(10, 8);
    let out = null;
    for (let i = 0; i < 8; i++) out = seg.push(frame(true));
    expect(out).toHaveLength(8);
  });
});
