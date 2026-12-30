/**
 * Stage 2 of building the avatar's built-in sign motion library (stage 1: training/build_avatar_library.py).
 *
 * For each sign, stage 1 ranked the clean training recordings from most to least typical. Here the
 * recognition model checks them in that order, and the first one it recognises as the right sign with
 * at least MIN_CONFIDENCE is kept, so the avatar never performs a recording the system itself would
 * misread. If none reaches it, the candidate with the highest score for its own sign is kept and flagged.
 *
 * Usage (from frontend/):
 *   npx vite-node scripts/build-avatar-library.ts            # writes public/signs/library.json
 *   npx vite-node scripts/build-avatar-library.ts -- --check # only checks the existing library
 * Exits with code 1 if any sign in the result is not recognised as itself.
 */
import fs from 'node:fs';
import path from 'node:path';

const MIN_CONFIDENCE = 0.9;
const CANDIDATES = path.resolve('../training/artifacts/avatar_candidates.json');
const OUT = path.resolve('public/signs/library.json');
const checkOnly = process.argv.includes('--check');

type TF = typeof import('@tensorflow/tfjs');
const tf: TF = await import(process.env.TFJS_NODE ?? '@tensorflow/tfjs');
const modelDir = path.resolve('public/models/signbridge');
const mj = JSON.parse(fs.readFileSync(path.join(modelDir, 'model.json'), 'utf8'));
const labels: string[] = JSON.parse(fs.readFileSync(path.join(modelDir, 'labels.json'), 'utf8')).labels;
const weights = Buffer.concat(mj.weightsManifest.flatMap((g: { paths: string[] }) => g.paths.map((p) => fs.readFileSync(path.join(modelDir, p)))));
const model = await tf.loadLayersModel(tf.io.fromMemory({
  modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g: { weights: unknown[] }) => g.weights),
  weightData: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
}));
const classify = (seqs: number[][][]): number[][] => {
  const t = tf.tensor3d(seqs);
  const p = model.predict(t) as import('@tensorflow/tfjs').Tensor;
  const out = p.arraySync() as number[][];
  t.dispose(); p.dispose();
  return out;
};
const top = (p: number[]) => { const i = p.indexOf(Math.max(...p)); return { gloss: labels[i], prob: p[i] }; };

const candidates: Record<string, number[][][]> = checkOnly
  ? Object.fromEntries(Object.entries(JSON.parse(fs.readFileSync(OUT, 'utf8')).signs as Record<string, number[][]>).map(([g, f]) => [g, [f]]))
  : JSON.parse(fs.readFileSync(CANDIDATES, 'utf8'));

const signs: Record<string, number[][]> = {};
let wrong = 0;
for (const [gloss, list] of Object.entries(candidates)) {
  const probs = classify(list);
  const own = probs.map((p) => p[labels.indexOf(gloss)]);
  let pick = probs.findIndex((p, i) => top(p).gloss === gloss && own[i] >= MIN_CONFIDENCE);
  const confident = pick >= 0;
  if (!confident) pick = own.indexOf(Math.max(...own));
  const t = top(probs[pick]);
  if (t.gloss !== gloss) wrong++;
  signs[gloss] = list[pick];
  console.log(`${t.gloss === gloss ? (confident ? 'ok   ' : 'weak ') : 'WRONG'} ${gloss.padEnd(12)} candidate ${String(pick + 1).padStart(2)}/${list.length}  recognised as ${t.gloss} ${(t.prob * 100).toFixed(0)}%`);
}

if (!checkOnly) {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify({
    version: 1,
    source: 'One recording per sign from the training data (Kaggle Google ASL Signs, ASL Citizen and WLASL landmarks, never video): '
      + 'the most typical clean recording that the recognition model identifies correctly. '
      + 'Built by training/build_avatar_library.py and frontend/scripts/build-avatar-library.ts.',
    signs,
  }));
  console.log(`wrote ${OUT} (${Math.round(fs.statSync(OUT).size / 1024)} KB)`);
}
console.log(`${Object.keys(signs).length - wrong}/${Object.keys(signs).length} recognised as themselves`);
process.exit(wrong ? 1 : 0);
