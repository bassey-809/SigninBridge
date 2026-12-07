/** Draws detected landmarks on top of the webcam image. */
import type { RawFrame } from '../types';

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const ARM_CONNECTIONS: [number, number][] = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

export function drawOverlay(canvas: HTMLCanvasElement, raw: RawFrame | null): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!raw) return;

  const line = (a: { x: number; y: number }, b: { x: number; y: number }, color: string, width: number) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    ctx.moveTo(a.x * w, a.y * h); ctx.lineTo(b.x * w, b.y * h); ctx.stroke();
  };
  const dot = (p: { x: number; y: number }, color: string, r: number) => {
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(p.x * w, p.y * h, r, 0, Math.PI * 2); ctx.fill();
  };

  if (raw.pose && raw.pose.length >= 17) {
    for (const [a, b] of ARM_CONNECTIONS) line(raw.pose[a], raw.pose[b], '#38bdf8', 4);
    for (const i of [0, 11, 12, 13, 14, 15, 16]) dot(raw.pose[i], '#38bdf8', 5);
  }
  for (const hand of raw.hands) {
    for (const [a, b] of HAND_CONNECTIONS) line(hand[a], hand[b], '#facc15', 3);
    for (const p of hand) dot(p, '#fde047', 3.5);
  }
  if (raw.face) {
    for (const i of [1, 13, 14, 61, 291, 33, 263, 70, 300, 105, 334]) if (raw.face[i]) dot(raw.face[i], '#f472b6', 3);
  }
}
