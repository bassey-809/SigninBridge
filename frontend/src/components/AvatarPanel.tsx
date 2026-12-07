import { useEffect, useState } from 'react';
import { CARD_MS, LETTER_MS, SIGN_MS } from '../config';
import { interpolateFrame } from '../lib/features';
import type { PlayItem } from '../types';
import { AvatarCanvas } from './AvatarCanvas';

export interface PlayRequest { key: number; items: PlayItem[]; text?: string }

/**
 * Right-hand panel: plays a list of signs on the avatar with captions underneath.
 * A sign with recorded motion is animated; a sign without motion shows a big caption card;
 * fingerspelled letters appear one by one.
 */
export function AvatarPanel({ request }: { request: PlayRequest | null }) {
  const [frame, setFrame] = useState<number[] | null>(null);
  const [index, setIndex] = useState(-1);
  const [slow, setSlow] = useState(false);
  const [run, setRun] = useState(0); // bump to replay

  useEffect(() => {
    if (!request || request.items.length === 0) { setFrame(null); setIndex(-1); return; }
    const items = request.items;
    const k = slow ? 1.7 : 1;
    const durations = items.map((it) => (it.frames ? SIGN_MS : it.kind === 'letter' ? LETTER_MS : CARD_MS) * k);
    const gap = 200 * k;
    const starts: number[] = [];
    let total = 0;
    for (const d of durations) { starts.push(total); total += d + gap; }
    const t0 = performance.now();
    let raf = 0;
    let shown = -1;

    const tick = () => {
      const t = performance.now() - t0;
      if (t >= total) { setIndex(items.length); setFrame(null); return; }
      let i = starts.length - 1;
      while (i > 0 && starts[i] > t) i--;
      if (i !== shown) { shown = i; setIndex(i); }
      const progress = (t - starts[i]) / durations[i];
      const frames = items[i].frames;
      setFrame(frames ? interpolateFrame(frames, Math.min(progress, 1) * (frames.length - 1)) : null);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [request?.key, run, slow]); // eslint-disable-line react-hooks/exhaustive-deps

  const items = request?.items ?? [];
  const current = index >= 0 && index < items.length ? items[index] : null;
  const showCard = current !== null && current.frames === null;

  return (
    <section aria-labelledby="avatar-title" className="card flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <h2 id="avatar-title" className="text-2xl font-extrabold">Sign avatar</h2>
        <div className="flex gap-2">
          <button className="btn-secondary" aria-pressed={slow} onClick={() => setSlow((s) => !s)}>Slow</button>
          <button className="btn-primary" disabled={items.length === 0} onClick={() => setRun((r) => r + 1)}>↻ Replay</button>
        </div>
      </div>

      <div className="relative">
        <AvatarCanvas frame={frame} label="Avatar performing the signs" />
        {showCard && current && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 rounded-2xl bg-slate-950/85 p-4 text-center">
            <p className={`${current.kind === 'letter' ? 'text-9xl' : 'text-6xl'} font-black text-yellow-300`}>{current.caption}</p>
            <p className="text-lg text-slate-200">
              {current.kind === 'letter' ? 'Fingerspelling' : 'No motion recorded for this sign yet'}
            </p>
          </div>
        )}
        {items.length === 0 && (
          <p className="absolute inset-x-4 bottom-4 rounded-xl bg-slate-950/85 p-3 text-center text-lg text-slate-100">
            The avatar signs the hearing person’s reply here. Type, speak or pick a phrase below.
          </p>
        )}
      </div>

      <div aria-live="polite" className="min-h-[5.5rem] rounded-xl bg-slate-950 p-3">
        {request?.text && <p className="text-2xl font-bold leading-snug">“{request.text}”</p>}
        {items.length > 0 && (
          <ol className="mt-2 flex flex-wrap gap-2" aria-label="Signs in this reply">
            {items.map((it, i) => (
              <li key={`${i}-${it.gloss}`} aria-current={i === index ? 'step' : undefined}
                  className={`rounded-lg px-3 py-1 text-xl font-bold ${i === index ? 'bg-yellow-300 text-slate-950' : i < index ? 'bg-slate-700 text-slate-300' : 'bg-slate-800 text-white'}`}>
                {it.caption}
              </li>
            ))}
          </ol>
        )}
      </div>
    </section>
  );
}
