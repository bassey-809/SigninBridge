/**
 * Measures how well runs of signs WITHOUT pauses are read, before and after continuous decoding.
 *
 * No public dataset has continuous ASL sentences in this vocabulary, so test sentences are built from
 * real isolated recordings of signers the model never saw: each sign is stretched to a random natural
 * length (0.6-1.3 s) and joined to the next by a short hand movement (2-8 frames), with the hands kept
 * up the whole time. Real signing also blends neighbouring signs, so real accuracy will be lower.
 *
 * The held-out signers are split in two: decoder settings are tuned on one half, results are reported
 * on the other.
 *
 * Usage (from frontend/):
 *   npx vite-node scripts/eval-continuous.ts -- <model dir> <folder of held-out sample JSON files>
 * Optional: TFJS_NODE=/path/to/node_modules/@tensorflow/tfjs-node for native speed.
 */
import fs from 'node:fs';
import path from 'node:path';
import { ACTIVE_WRIST_Y_MAX, BLOCKS, END_GAP_FRAMES } from '../src/config';
import { bestCut, candidatePieces, type Candidates, type DecodeOptions, DEFAULT_DECODE } from '../src/lib/continuous';
import { REST_FRAME, framesToSequence, interpolateFrame, resampleNearest } from '../src/lib/features';
import { SignSegmenter } from '../src/lib/segmenter';
import type { FeatureFrame } from '../src/types';

const [modelDir, dataDir] = process.argv.slice(2).filter((a) => a !== '--');
if (!modelDir || !dataDir) { console.error('usage: eval-continuous.ts <model dir> <data dir>'); process.exit(1); }

// ---------------------------------------------------------------- model
type TF = typeof import('@tensorflow/tfjs');
const tf: TF = await import(process.env.TFJS_NODE ?? '@tensorflow/tfjs');
const mj = JSON.parse(fs.readFileSync(path.join(modelDir, 'model.json'), 'utf8'));
const labels: string[] = JSON.parse(fs.readFileSync(path.join(modelDir, 'labels.json'), 'utf8')).labels;
const weights = Buffer.concat(mj.weightsManifest.flatMap((g: { paths: string[] }) => g.paths.map((p) => fs.readFileSync(path.join(modelDir, p)))));
const model = await tf.loadLayersModel(tf.io.fromMemory({
  modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g: { weights: unknown[] }) => g.weights),
  weightData: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
}));
function classify(seqs: number[][][]): number[][] {
  const out: number[][] = [];
  for (let s = 0; s < seqs.length; s += 512) {
    const t = tf.tensor3d(seqs.slice(s, s + 512));
    const p = model.predict(t) as import('@tensorflow/tfjs').Tensor;
    out.push(...(p.arraySync() as number[][]));
    t.dispose(); p.dispose();
  }
  return out;
}
const argmax = (p: number[]) => labels[p.indexOf(Math.max(...p))];

// ---------------------------------------------------------------- data
interface Sample { label: string; frames: number[][]; signer: string }
const files: string[] = [];
(function walk(d: string) { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (p.endsWith('.json')) files.push(p); } })(dataDir);
const samples: Sample[] = files.map((f) => JSON.parse(fs.readFileSync(f, 'utf8'))).filter((s: Sample) => labels.includes(s.label));
const signers = [...new Set(samples.map((s) => s.signer))].sort();
const tuneSigners = new Set(signers.filter((_, i) => i % 2 === 0));
const pools = { tune: samples.filter((s) => tuneSigners.has(s.signer)), test: samples.filter((s) => !tuneSigners.has(s.signer)) };
console.log(`${samples.length} held-out samples, ${signers.length} signers (tune ${pools.tune.length} / test ${pools.test.length} samples)`);

function rng(seed: number) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

/** Same "hands raised" rule as extractFeatures(): a present hand whose wrist is above signing height. */
const handsUp = (f: number[]) => [BLOCKS.left.start, BLOCKS.right.start].some((st) => (f[st] !== 0 || f[st + 1] !== 0) && f[st + 1] < ACTIVE_WRIST_Y_MAX);
const toFrame = (f: number[]): FeatureFrame => ({ f, hands: handsUp(f) });

/** One synthetic sentence: k signs back to back, hands never dropping in between. */
function makeSentence(pool: Sample[], k: number, r: () => number) {
  const ref: string[] = [];
  const stream: FeatureFrame[] = Array.from({ length: 8 }, () => ({ f: REST_FRAME.slice(), hands: false }));
  let prev: number[] | null = null;
  for (let n = 0; n < k; n++) {
    const s = pool[Math.floor(r() * pool.length)];
    ref.push(s.label);
    const seq = resampleNearest(s.frames, 18 + Math.floor(r() * 23));
    if (prev) {
      const g = 2 + Math.floor(r() * 7);
      for (let t = 1; t <= g; t++) stream.push(toFrame(interpolateFrame([prev, seq[0]], t / (g + 1))));
    }
    for (const f of seq) stream.push(toFrame(f));
    prev = seq[seq.length - 1];
  }
  for (let t = 0; t < END_GAP_FRAMES + 2; t++) stream.push({ f: REST_FRAME.slice(), hands: false });
  return { ref, stream };
}

function segments(stream: FeatureFrame[], maxFrames: number): FeatureFrame[][] {
  const seg = new SignSegmenter(END_GAP_FRAMES, maxFrames);
  const out: FeatureFrame[][] = [];
  for (const f of stream) { const s = seg.push(f); if (s) out.push(s); }
  return out;
}

function editDistance(a: string[], b: string[]): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array<number>(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length][b.length];
}

// ---------------------------------------------------------------- build sentences + classify every piece once
const SUPER: DecodeOptions = { ...DEFAULT_DECODE, minLen: 9, maxLen: 60, singleMaxLen: 0 };
interface Prepared { ref: string[]; baseline: string[]; runs: { c: Candidates; probs: number[][]; wholeProbs: number[] | null }[] }
function prepare(pool: Sample[], n: number, seed: number): Prepared[] {
  const r = rng(seed);
  const out: Prepared[] = [];
  for (let s = 0; s < n; s++) {
    const { ref, stream } = makeSentence(pool, 1 + (s % 4), r);
    // Today: segmenter with the old 4-second limit, one sign per segment.
    const baseline = segments(stream, 120).map(framesToSequence).filter((x): x is number[][] => !!x).map((q) => argmax(classify([q])[0]));
    const runs = segments(stream, 300).map((seg) => {
      const c = candidatePieces(seg, SUPER);
      return { c, probs: c.pieces.length ? classify(c.pieces.map((p) => p.seq)) : [], wholeProbs: c.whole ? classify([c.whole])[0] : null };
    });
    out.push({ ref, baseline, runs });
  }
  return out;
}

function decode(p: Prepared, opt: DecodeOptions): string[] {
  const words: string[] = [];
  for (const run of p.runs) {
    if (!run.c.whole || !run.wholeProbs) continue;
    if (run.c.T <= opt.singleMaxLen || run.c.T < 2 * opt.minLen) { words.push(argmax(run.wholeProbs)); continue; }
    const keep = run.c.pieces.map((q, k) => ({ q, k })).filter(({ q }) => { const L = run.c.pos[q.j] - run.c.pos[q.i]; return L >= opt.minLen && L <= opt.maxLen; });
    const signs = bestCut({ ...run.c, pieces: keep.map((x) => x.q) }, keep.map((x) => run.probs[x.k]), opt);
    words.push(...(signs.length ? signs.map((s) => argmax(s.probs)) : [argmax(run.wholeProbs)]));
  }
  return words;
}

function score(ps: Prepared[], words: (p: Prepared) => string[]) {
  let err = 0, refN = 0, exact = 0, single = 0, singleN = 0;
  const byK: Record<number, { exact: number; n: number }> = {};
  for (const p of ps) {
    const w = words(p);
    err += editDistance(p.ref, w); refN += p.ref.length;
    const ok = w.join(' ') === p.ref.join(' ');
    exact += ok ? 1 : 0;
    (byK[p.ref.length] ??= { exact: 0, n: 0 }); byK[p.ref.length].n++; byK[p.ref.length].exact += ok ? 1 : 0;
    if (p.ref.length === 1) { singleN++; single += ok ? 1 : 0; }
  }
  return { wordAcc: 1 - err / refN, exact: exact / ps.length, single: single / singleN, byK };
}

const t0 = Date.now();
const tune = prepare(pools.tune, 240, 1);
const test = prepare(pools.test, 400, 2);
console.log(`prepared ${tune.length + test.length} sentences in ${((Date.now() - t0) / 1000).toFixed(0)} s`);

// ---------------------------------------------------------------- tune on the tune half
let bestOpt = DEFAULT_DECODE, bestScore = -1;
for (const signBonus of [0, 0.5, 1, 1.5, 2, 3])
  for (const gapCost of [0, 0.03, 0.1])
    for (const maxGap of [6, 9, 12])
      for (const minLen of [9, 12, 15])
        for (const maxLen of [45, 54, 60])
          for (const singleMaxLen of [0, 24, 36]) {
            const opt = { ...DEFAULT_DECODE, signBonus, gapCost, maxGap, minLen, maxLen, singleMaxLen };
            const s = score(tune, (p) => decode(p, opt));
            const objective = s.wordAcc + 0.5 * s.single;   // do not trade away single-sign accuracy
            if (objective > bestScore) { bestScore = objective; bestOpt = opt; }
          }
console.log('tuned settings:', JSON.stringify(bestOpt));

// ---------------------------------------------------------------- report on the test half
const fmt = (s: ReturnType<typeof score>) =>
  `words right ${(100 * s.wordAcc).toFixed(1)}% | whole sentence right ${(100 * s.exact).toFixed(1)}% | single signs ${(100 * s.single).toFixed(1)}% | ` +
  Object.entries(s.byK).map(([k, v]) => `${k} sign${k === '1' ? '' : 's'}: ${(100 * v.exact / v.n).toFixed(0)}%`).join(', ');
console.log(`\nTEST (${test.length} sentences of 1-4 signs from signers not used for tuning or training)`);
console.log('before (pause needed): ' + fmt(score(test, (p) => p.baseline)));
console.log('after  (continuous):   ' + fmt(score(test, (p) => decode(p, bestOpt))));
console.log('after, default settings in the app: ' + fmt(score(test, (p) => decode(p, DEFAULT_DECODE))));
