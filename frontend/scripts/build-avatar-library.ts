/**
 * Stage 2 of building the avatar's built-in sign motion library (stage 1: training/build_avatar_library.py).
 *
 * For each sign, stage 1 ranked the clean training recordings from most to least typical. Here the
 * recognition model checks them in that order, and the first one it recognises as the right sign with
 * at least MIN_CONFIDENCE is kept, so the avatar never performs a recording the system itself would
 * misread. If none reaches it, the candidate with the highest score for its own sign is kept as "weak"
 * when it is still recognised as itself with at least MIN_KEEP; otherwise the sign gets no motion (the
 * avatar shows a caption card for it).
 *
 * Output: public/signs/index.json (the list of signs, loaded when the app starts) and one file per sign,
 * public/signs/motion/<GLOSS>.json, downloaded only when the avatar performs that sign.
 *
 * Usage (from frontend/):
 *   npx vite-node scripts/build-avatar-library.ts            # writes public/signs/
 *   npx vite-node scripts/build-avatar-library.ts -- --check # only checks the existing library
 * Exits with code 1 if any sign in the result is not recognised as itself.
 */
import fs from 'node:fs';
import path from 'node:path';

const MIN_CONFIDENCE = 0.9;
const MIN_KEEP = 0.6;
const CANDIDATES = path.resolve('../training/artifacts/avatar_candidates.json');
const DIR = path.resolve('public/signs');
const INDEX = path.join(DIR, 'index.json');
const MOTION = path.join(DIR, 'motion');
const checkOnly = process.argv.includes('--check');

type TF = typeof import('@tensorflow/tfjs');
const tf: TF = await import(process.env.TFJS_NODE ?? '@tensorflow/tfjs');
async function loadModel(dir: string) {
  const mj = JSON.parse(fs.readFileSync(path.join(dir, 'model.json'), 'utf8'));
  const labels: string[] = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json'), 'utf8')).labels;
  const weights = Buffer.concat(mj.weightsManifest.flatMap((g: { paths: string[] }) => g.paths.map((p) => fs.readFileSync(path.join(dir, p)))));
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
  return { labels, classify };
}
// Core signs are checked the way the app reads them by default (only the core signs allowed);
// every other sign against all ~265 signs.
const full = await loadModel(path.resolve('public/models/signbridge'));
const coreList: string[] = JSON.parse(fs.readFileSync(path.resolve('public/models/signbridge/labels.json'), 'utf8')).core ?? [];
const coreIdx = coreList.map((g) => full.labels.indexOf(g));
const core = {
  labels: coreList,
  classify: (seqs: number[][][]) => full.classify(seqs).map((p) => {
    const q = coreIdx.map((i) => p[i]);
    const sum = q.reduce((a, b) => a + b, 0) || 1;
    return q.map((v) => v / sum);
  }),
};
const models = [core, full];
const top = (p: number[], labels: string[]) => { const i = p.indexOf(Math.max(...p)); return { gloss: labels[i], prob: p[i] }; };

const candidates: Record<string, number[][][]> = checkOnly
  ? Object.fromEntries((JSON.parse(fs.readFileSync(INDEX, 'utf8')).signs as string[])
    .map((g) => [g, [JSON.parse(fs.readFileSync(path.join(MOTION, `${g}.json`), 'utf8')).frames]]))
  : JSON.parse(fs.readFileSync(CANDIDATES, 'utf8'));

const signs: Record<string, number[][]> = {};
let wrong = 0;
const dropped: string[] = [];
for (const [gloss, list] of Object.entries(candidates)) {
  const m = models.find((x) => x.labels.includes(gloss));
  if (!m) { dropped.push(gloss); console.log(`drop  ${gloss.padEnd(14)} no model knows this sign`); continue; }
  const labels = m.labels;
  const probs = m.classify(list);
  const own = probs.map((p) => p[labels.indexOf(gloss)]);
  let pick = probs.findIndex((p, i) => top(p, labels).gloss === gloss && own[i] >= MIN_CONFIDENCE);
  const confident = pick >= 0;
  if (!confident) pick = own.indexOf(Math.max(...own));
  const t = top(probs[pick], labels);
  const good = t.gloss === gloss && own[pick] >= MIN_KEEP;
  if (!good && checkOnly) wrong++;
  if (good) signs[gloss] = list[pick];
  else dropped.push(gloss);
  const status = good ? (confident ? 'ok   ' : 'weak ') : checkOnly ? 'WRONG' : 'drop ';
  console.log(`${status} ${gloss.padEnd(14)} candidate ${String(pick + 1).padStart(2)}/${list.length}  recognised as ${t.gloss} ${(t.prob * 100).toFixed(0)}%`);
}

if (!checkOnly) {
  fs.rmSync(MOTION, { recursive: true, force: true });
  fs.mkdirSync(MOTION, { recursive: true });
  for (const [gloss, frames] of Object.entries(signs)) {
    fs.writeFileSync(path.join(MOTION, `${gloss}.json`), JSON.stringify({ gloss, frames }));
  }
  fs.writeFileSync(INDEX, JSON.stringify({
    version: 2,
    source: 'One recording per sign from the training data (Kaggle Google ASL Signs, ASL Citizen and WLASL landmarks, never video): '
      + 'the most typical clean recording that the recognition model identifies correctly. '
      + 'Built by training/build_avatar_library.py and frontend/scripts/build-avatar-library.ts.',
    signs: Object.keys(signs).sort(),
  }));
  fs.rmSync(path.join(DIR, 'library.json'), { force: true });   // the single-file format used before version 2
  console.log(`wrote ${INDEX} and ${Object.keys(signs).length} motion files; no motion for: ${dropped.join(' ') || '-'}`);
}
const total = Object.keys(candidates).length;
console.log(`${total - wrong}/${total} recognised as themselves`);
process.exit(wrong ? 1 : 0);
