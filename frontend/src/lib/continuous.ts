/**
 * Continuous signing: several signs in a row without dropping the hands in between.
 *
 * The isolated-sign model only knows how to name ONE sign in a window. To read a run of signs we try
 * the possible ways of cutting the run into pieces, ask the model how sure it is about each piece,
 * and keep the cut whose pieces it is most sure about (dynamic programming, like splitting a sentence
 * written without spaces into words). Short stretches between signs (the hands travelling from one
 * sign to the next) may be skipped.
 *
 * All candidate pieces are classified in one batch, so a 5-second run costs one model call.
 */
import { framesToSequence, trimToActive } from './features';
import type { FeatureFrame } from '../types';

export interface DecodeOptions {
  /** Cut positions are tried every `step` frames. */
  step: number;
  /** Shortest and longest piece that can be one sign, in frames (30 fps). */
  minLen: number;
  maxLen: number;
  /** Longest stretch that may be skipped between two signs. */
  maxGap: number;
  /** Score added per sign: higher = prefers more, shorter signs. */
  signBonus: number;
  /** Score subtracted per skipped frame. */
  gapCost: number;
  /** Runs no longer than this are read as a single sign (as before), without trying to split them. */
  singleMaxLen: number;
}

/** Tuned on synthetic sentences built from signers the model never saw (frontend/scripts/eval-continuous.ts). */
export const DEFAULT_DECODE: DecodeOptions = {
  step: 3, minLen: 15, maxLen: 45, maxGap: 6, signBonus: 0, gapCost: 0.03, singleMaxLen: 36,
};

export interface DecodedSign {
  start: number;          // frame index inside the trimmed run
  end: number;            // exclusive
  sequence: number[][];   // SEQ_LEN x FEATURE_DIM, what the model saw
  probs: number[];        // model output for this piece
}

/** Classify many SEQ_LEN x FEATURE_DIM sequences at once; returns one probability vector per sequence. */
export type BatchClassifier = (sequences: number[][][]) => number[][];

export interface Candidates {
  T: number;                                   // length of the trimmed run
  pos: number[];                               // cut positions 0..T
  pieces: { i: number; j: number; seq: number[][] }[];   // piece = frames [pos[i], pos[j])
  whole: number[][] | null;                    // the whole run as one sign
}

const maxOf = (p: number[]) => p.reduce((m, v) => (v > m ? v : m), 0);

/** Step 1: list the pieces worth classifying. */
export function candidatePieces(frames: FeatureFrame[], opt: DecodeOptions = DEFAULT_DECODE): Candidates {
  const run = trimToActive(frames);
  const T = run.length;
  const whole = framesToSequence(run);
  const pos: number[] = [];
  const pieces: Candidates['pieces'] = [];
  if (!whole || T <= opt.singleMaxLen || T < 2 * opt.minLen) return { T, pos, pieces, whole };
  for (let p = 0; p < T; p += opt.step) pos.push(p);
  pos.push(T);
  for (let i = 0; i < pos.length; i++) {
    for (let j = i + 1; j < pos.length; j++) {
      const len = pos[j] - pos[i];
      if (len < opt.minLen) continue;
      if (len > opt.maxLen) break;
      const seq = framesToSequence(run.slice(pos[i], pos[j]));
      if (seq) pieces.push({ i, j, seq });
    }
  }
  return { T, pos, pieces, whole };
}

/** Step 2: choose the best way to cut the run, given the model's output for every piece. */
export function bestCut(c: Candidates, probs: number[][], opt: DecodeOptions = DEFAULT_DECODE): DecodedSign[] {
  const { pos, pieces } = c;
  const byEnd: { i: number; k: number }[][] = pos.map(() => []);
  pieces.forEach((p, k) => byEnd[p.j].push({ i: p.i, k }));
  // best[j] = best score for reading frames [0, pos[j]); back[j] remembers how we got there.
  const best = new Array<number>(pos.length).fill(-Infinity);
  const back: ({ from: number; k: number | null } | null)[] = pos.map(() => null);
  best[0] = 0;
  for (let j = 1; j < pos.length; j++) {
    for (let i = j - 1; i >= 0 && pos[j] - pos[i] <= opt.maxGap; i--) {   // skip a short stretch
      const s = best[i] - opt.gapCost * (pos[j] - pos[i]);
      if (s > best[j]) { best[j] = s; back[j] = { from: i, k: null }; }
    }
    for (const { i, k } of byEnd[j]) {                                     // one sign
      const s = best[i] + Math.log(Math.max(maxOf(probs[k]), 1e-6)) + opt.signBonus;
      if (s > best[j]) { best[j] = s; back[j] = { from: i, k }; }
    }
  }
  const out: DecodedSign[] = [];
  for (let j = pos.length - 1; j > 0 && back[j];) {
    const b = back[j]!;
    if (b.k !== null) out.push({ start: pos[b.from], end: pos[j], sequence: pieces[b.k].seq, probs: probs[b.k] });
    j = b.from;
  }
  return out.reverse();
}

/**
 * Split one run of frames (from the segmenter) into signs, in order.
 * Short runs are read as one sign, exactly as before. An empty list means nothing sign-like was found.
 */
export function decodeContinuous(frames: FeatureFrame[], classify: BatchClassifier, opt: DecodeOptions = DEFAULT_DECODE): DecodedSign[] {
  const c = candidatePieces(frames, opt);
  if (!c.whole) return [];
  const single = (): DecodedSign[] => [{ start: 0, end: c.T, sequence: c.whole!, probs: classify([c.whole!])[0] }];
  if (c.pieces.length === 0) return single();
  const signs = bestCut(c, classify(c.pieces.map((p) => p.seq)), opt);
  return signs.length > 0 ? signs : single();
}
