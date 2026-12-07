import { useEffect, useRef } from 'react';
import { interpolateFrame } from '../lib/features';
import { drawAvatar } from '../lib/avatarDraw';
import { SIGN_MS } from '../config';

/** Draws one frame of the placeholder avatar (null = idle pose). Swap this component for a 3D one later. */
export function AvatarCanvas({ frame, label }: { frame: number[] | null; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext('2d');
    if (c && ctx) drawAvatar(ctx, c.width, c.height, frame);
  }, [frame]);
  return <canvas ref={ref} width={560} height={560} role="img" aria-label={label} className="aspect-square w-full rounded-2xl border border-slate-600" />;
}

/** Plays one recorded sign on a loop (used for previews in the Collect and Admin pages). */
export function LoopPlayer({ frames, label }: { frames: number[][]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    let raf = 0;
    const t0 = performance.now();
    const tick = () => {
      const phase = ((performance.now() - t0) % (SIGN_MS + 500)) / SIGN_MS; // short pause between loops
      drawAvatar(ctx, c.width, c.height, interpolateFrame(frames, Math.min(phase, 1) * (frames.length - 1)));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [frames]);
  return <canvas ref={ref} width={420} height={420} role="img" aria-label={label} className="aspect-square w-full max-w-xs rounded-2xl border border-slate-600" />;
}
