import { describe, expect, it } from 'vitest';
import { DEFAULT_DECODE, bestCut, candidatePieces, decodeContinuous, type Candidates } from './continuous';
import { FEATURE_DIM } from '../config';
import type { FeatureFrame } from '../types';

/** A run of T hands-up frames whose first feature value tells which "sign" the frame belongs to. */
function run(labels: number[]): FeatureFrame[] {
  return labels.map((l) => ({ f: Array.from({ length: FEATURE_DIM }, (_, k) => (k === 0 ? l : 0.1)), hands: true }));
}
/** Fake model: confident when every frame of a piece belongs to the same sign, unsure otherwise. */
const fake = (seqs: number[][][]) => seqs.map((s) => {
  const ids = new Set(s.map((f) => f[0]));
  const p = [0.05, 0.05, 0.05];
  if (ids.size === 1) p[[...ids][0] as number] = 0.9;
  else p[0] = 0.3;
  return p;
});

describe('continuous signing decoder', () => {
  it('reads a short run as one sign, as before', () => {
    const out = decodeContinuous(run(new Array(30).fill(1)), fake);
    expect(out).toHaveLength(1);
    expect(out[0].probs[1]).toBeCloseTo(0.9);
  });

  it('splits two signs made without a pause', () => {
    const out = decodeContinuous(run([...new Array(30).fill(1), ...new Array(30).fill(2)]), fake);
    expect(out.map((s) => s.probs.indexOf(Math.max(...s.probs)))).toEqual([1, 2]);
    expect(out[0].end).toBeLessThanOrEqual(out[1].start);
    expect(Math.abs(out[0].end - 30)).toBeLessThanOrEqual(DEFAULT_DECODE.step);
  });

  it('splits three signs', () => {
    const labels = [...new Array(27).fill(1), ...new Array(30).fill(2), ...new Array(33).fill(0)];
    const out = decodeContinuous(run(labels), fake);
    expect(out.map((s) => s.probs.indexOf(Math.max(...s.probs)))).toEqual([1, 2, 0]);
  });

  it('only builds pieces within the length limits', () => {
    const c = candidatePieces(run(new Array(120).fill(1)));
    for (const p of c.pieces) {
      const len = c.pos[p.j] - c.pos[p.i];
      expect(len).toBeGreaterThanOrEqual(DEFAULT_DECODE.minLen);
      expect(len).toBeLessThanOrEqual(DEFAULT_DECODE.maxLen);
    }
  });

  it('prefers skipping a short transition over a doubtful sign', () => {
    // cut positions 0,3,...,12: pieces [0,6) and [6,12) are confident; [0,12) is not
    const c: Candidates = { T: 12, pos: [0, 3, 6, 9, 12], whole: null, pieces: [
      { i: 0, j: 2, seq: [] }, { i: 2, j: 4, seq: [] }, { i: 0, j: 4, seq: [] },
    ] };
    const out = bestCut(c, [[0.9, 0.1], [0.1, 0.9], [0.4, 0.6]], { ...DEFAULT_DECODE, signBonus: 0 });
    expect(out.map((s) => [s.start, s.end])).toEqual([[0, 6], [6, 12]]);
  });
});
