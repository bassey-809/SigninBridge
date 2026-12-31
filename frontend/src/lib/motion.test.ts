import { describe, expect, it } from 'vitest';
import { BLOCKS, FEATURE_DIM } from '../config';
import { ease, fillGaps, prepareClip, sampleClip, smoothClip } from './motion';

const frame = (x: number, hand: boolean) => {
  const f = new Array<number>(FEATURE_DIM).fill(0);
  for (let k = 0; k < BLOCKS.pose.len; k++) f[k] = x + k * 0.01;
  if (hand) for (let k = 0; k < BLOCKS.left.len; k++) f[BLOCKS.left.start + k] = x + 1;
  return f;
};

describe('motion clean-up', () => {
  it('fills a lost hand from the frames around it instead of dropping it', () => {
    const out = fillGaps([frame(0, true), frame(1, false), frame(2, true)]);
    expect(out[1][BLOCKS.left.start]).toBeCloseTo(2, 9);
  });

  it('holds a lost hand only briefly at the ends of a clip', () => {
    const frames = [...Array(10)].map((_, i) => frame(i, i === 9));
    const out = fillGaps(frames);
    expect(out[5][BLOCKS.left.start]).toBe(10);   // within 4 frames of the last seen hand
    expect(out[4][BLOCKS.left.start]).toBe(0);    // too far: left out
  });

  it('removes jitter but keeps a steady movement where it is', () => {
    const steady = [...Array(9)].map((_, i) => frame(i, false));
    const shaky = steady.map((f, i) => f.map((v, k) => (k < BLOCKS.pose.len ? v + (i % 2 ? 0.3 : -0.3) : v)));
    const smooth = smoothClip(shaky);
    expect(Math.abs(smooth[4][0] - 4)).toBeLessThan(0.1);
    expect(smoothClip(steady)[4][0]).toBeCloseTo(4, 6);
  });

  it('passes through the recorded frames and curves smoothly between them', () => {
    const clip = prepareClip([0, 1, 4, 9, 16].map((v) => frame(v, true)));
    expect(sampleClip(clip, 2)[0]).toBeCloseTo(clip[2][0], 9);
    const mid = sampleClip(clip, 2.5)[0];
    expect(mid).toBeGreaterThan(clip[2][0]);
    expect(mid).toBeLessThan(clip[3][0]);
  });

  it('eases in and out', () => {
    expect(ease(0)).toBe(0);
    expect(ease(1)).toBe(1);
    expect(ease(0.5)).toBeCloseTo(0.5, 9);
    expect(ease(0.1)).toBeLessThan(0.1);
  });
});
