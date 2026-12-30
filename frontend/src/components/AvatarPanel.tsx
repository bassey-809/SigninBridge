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
    <section aria-labelledby="avatar-title" className="panel flex flex-col">
      <div className="panel-header">
        <div>
          <h2 id="avatar-title" className="panel-title">Signing avatar</h2>
          <p className="hint">English to sign language</p>
        </div>
        <div className="flex gap-2">
          <button className="btn-secondary" aria-pressed={slow} onClick={() => setSlow((s) => !s)}>Slow motion</button>
          <button className="btn-secondary" disabled={items.length === 0} onClick={() => setRun((r) => r + 1)}>Replay</button>
        </div>
      </div>

      <div className="p-5">
        <div className="relative mx-auto max-w-md">
          <AvatarCanvas frame={frame} label="Avatar performing the signs" />
          {showCard && current && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 rounded bg-white/95 p-4 text-center">
              <p className={`${current.kind === 'letter' ? 'text-8xl' : 'text-5xl'} font-semibold text-brand`}>{current.caption}</p>
              <p className="text-sm text-muted">
                {current.kind === 'letter' ? 'Fingerspelling' : 'No motion recorded for this sign yet'}
              </p>
            </div>
          )}
          {items.length === 0 && (
            <p className="absolute inset-x-3 bottom-3 rounded-sm bg-white/95 px-3 py-2 text-center text-sm text-muted ring-1 ring-line">
              Staff replies are signed here. Speak, type or choose a phrase below.
            </p>
          )}
        </div>
      </div>

      <div aria-live="polite" className="mt-auto min-h-[6rem] border-t border-line bg-canvas px-5 py-4">
        <p className="eyebrow">Now signing</p>
        {request?.text ? <p className="mt-1 text-xl font-semibold leading-snug">“{request.text}”</p> : <p className="mt-1 text-muted">Nothing yet.</p>}
        {items.length > 0 && (
          <ol className="mt-2 flex flex-wrap gap-1.5" aria-label="Signs in this reply">
            {items.map((it, i) => (
              <li key={`${i}-${it.gloss}`} aria-current={i === index ? 'step' : undefined}
                  className={`rounded-sm px-2 py-0.5 font-mono text-sm font-semibold ${i === index ? 'bg-brand text-white' : i < index ? 'bg-white text-muted ring-1 ring-line' : 'bg-white text-ink ring-1 ring-line-strong'}`}>
                {it.caption}
              </li>
            ))}
          </ol>
        )}
      </div>
    </section>
  );
}
