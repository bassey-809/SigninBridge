/**
 * Placeholder avatar renderer: draws an upper-body figure from one feature vector.
 * The sign motion library stores recorded landmark sequences, so playing a sign = drawing its frames.
 *
 * UPGRADE PATH (3D): replace <AvatarCanvas frame={...}/> with a React Three Fiber component that takes
 * the same `frame` (180 numbers) or maps landmarks to a rigged humanoid's bones. Nothing else changes.
 */
import { BLOCKS } from '../config';
import { REST_FRAME } from './features';
import { HAND_CONNECTIONS } from './overlay';

const present = (f: number[], start: number, len: number) => {
  for (let i = start; i < start + len; i++) if (f[i] !== 0) return true;
  return false;
};

export function drawAvatar(ctx: CanvasRenderingContext2D, w: number, h: number, frame: number[] | null): void {
  const f = frame ?? REST_FRAME;
  const S = h / 5.4;            // pixels per shoulder-width
  const cx = w / 2;
  const cy = h * 0.4;           // shoulder line
  const X = (v: number) => cx + v * S;
  const Y = (v: number) => cy + v * S;
  const pose = (k: number): [number, number] => [X(f[k * 3]), Y(f[k * 3 + 1])];

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, w, h);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // torso
  const [lx, ly] = pose(1);
  const [rx, ry] = pose(2);
  ctx.fillStyle = '#334155';
  ctx.beginPath();
  ctx.moveTo(lx, ly); ctx.lineTo(rx, ry); ctx.lineTo(X(-0.7), Y(3.1)); ctx.lineTo(X(0.7), Y(3.1));
  ctx.closePath(); ctx.fill();

  // head + neck
  const [nx, ny] = pose(0);
  ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 0.2 * S;
  ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(nx, ny + 0.3 * S); ctx.stroke();
  ctx.fillStyle = '#cbd5e1';
  ctx.beginPath(); ctx.ellipse(nx, ny - 0.05 * S, 0.46 * S, 0.58 * S, 0, 0, Math.PI * 2); ctx.fill();

  // face
  ctx.fillStyle = '#0f172a'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 0.03 * S;
  if (present(f, BLOCKS.face.start, BLOCKS.face.len)) {
    const fp = (k: number): [number, number] => [X(f[BLOCKS.face.start + k * 3]), Y(f[BLOCKS.face.start + k * 3 + 1])];
    for (const k of [5, 6]) { const [x, y] = fp(k); ctx.beginPath(); ctx.arc(x, y, 0.04 * S, 0, Math.PI * 2); ctx.fill(); }
    for (const [a, b] of [[7, 9], [8, 10]]) { const [x1, y1] = fp(a); const [x2, y2] = fp(b); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); }
    ctx.beginPath();
    [3, 1, 4, 2].forEach((k, i) => { const [x, y] = fp(k); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.closePath(); ctx.stroke();
  } else {
    for (const dx of [-0.16, 0.16]) { ctx.beginPath(); ctx.arc(nx + dx * S, ny - 0.2 * S, 0.04 * S, 0, Math.PI * 2); ctx.fill(); }
    ctx.beginPath(); ctx.arc(nx, ny + 0.12 * S, 0.12 * S, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke();
  }

  // arms: shoulder -> elbow -> wrist
  ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 0.17 * S;
  for (const [s, e, wr] of [[1, 3, 5], [2, 4, 6]]) {
    const a = pose(s); const b = pose(e); const c = pose(wr);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.stroke();
  }

  // hands
  for (const block of [BLOCKS.left, BLOCKS.right]) {
    if (!present(f, block.start, block.len)) continue;
    const hp = (j: number): [number, number] => [X(f[block.start + j * 3]), Y(f[block.start + j * 3 + 1])];
    ctx.strokeStyle = '#fcd34d'; ctx.lineWidth = 0.05 * S;
    for (const [a, b] of HAND_CONNECTIONS) { const p = hp(a); const q = hp(b); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
    ctx.fillStyle = '#fef08a';
    for (let j = 0; j < 21; j++) { const [x, y] = hp(j); ctx.beginPath(); ctx.arc(x, y, 0.04 * S, 0, Math.PI * 2); ctx.fill(); }
  }
}
