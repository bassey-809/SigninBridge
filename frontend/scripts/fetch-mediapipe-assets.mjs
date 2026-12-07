// Optional: make the app fully offline by hosting the MediaPipe models and WASM yourself.
//   npm run fetch-assets      then put   VITE_MEDIAPIPE_LOCAL=true   in frontend/.env.local
// Downloads the three .task models into public/mediapipe/ and copies the WASM runtime from node_modules.
import { mkdir, writeFile, cp } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'public', 'mediapipe');
const base = 'https://storage.googleapis.com/mediapipe-models';
const models = {
  'hand_landmarker.task': `${base}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  'pose_landmarker_lite.task': `${base}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
  'face_landmarker.task': `${base}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
};

await mkdir(out, { recursive: true });
for (const [name, url] of Object.entries(models)) {
  process.stdout.write(`Downloading ${name} ... `);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} -> HTTP ${res.status}`);
  await writeFile(join(out, name), Buffer.from(await res.arrayBuffer()));
  console.log('done');
}
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
if (!existsSync(wasmSrc)) throw new Error('Run "npm install" first so the WASM files exist in node_modules.');
await cp(wasmSrc, join(out, 'wasm'), { recursive: true });
console.log('Copied WASM runtime. Now set VITE_MEDIAPIPE_LOCAL=true in frontend/.env.local and restart "npm run dev".');
