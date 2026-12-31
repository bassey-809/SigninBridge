import { Component, Suspense, lazy, useEffect, useState, type ReactNode } from 'react';
import { CARD_MS, LETTER_MS, SIGN_MS } from '../config';
import { prepareClip, sampleClip, transition } from '../lib/motion';
import type { PlayItem } from '../types';
import { AvatarCanvas } from './AvatarCanvas';
import { sentenceType } from '../lib/avatarLife';

export interface PlayRequest { key: number; items: PlayItem[]; text?: string }

const Avatar3D = lazy(() => import('./Avatar3D'));

/** If the 3D code itself fails to load (offline, old browser), show the 2D figure instead. */
class Fallback extends Component<{ fallback: ReactNode; onError: () => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch() { this.props.onError(); }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

/**
 * Right-hand panel: plays a list of signs on the avatar with captions underneath.
 * A sign with recorded motion is animated; a sign without motion shows a big caption card;
 * fingerspelled letters appear one by one.
 */
export function AvatarPanel({ request, use3d = true }: { request: PlayRequest | null; use3d?: boolean }) {
  const [frame, setFrame] = useState<number[] | null>(null);
  const [index, setIndex] = useState(-1);
  const [slow, setSlow] = useState(false);
  const [run, setRun] = useState(0); // bump to replay
  const [failed3d, setFailed3d] = useState<string | null>(null);

  useEffect(() => {
    if (!request || request.items.length === 0) { setFrame(null); setIndex(-1); return; }
    const items = request.items;
    // Smooth each recorded sign once (fill tracking gaps, remove jitter) before playing it.
    const clips = items.map((it) => (it.frames ? prepareClip(it.frames) : null));
    const k = slow ? 1.7 : 1;
    const durations = items.map((it) => (it.frames ? SIGN_MS : it.kind === 'letter' ? LETTER_MS : CARD_MS) * k);
    const gap = 280 * k; // time to move from one sign into the next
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
      const clip = clips[i], next = clips[i + 1];
      if (clip && progress > 1 && next) {
        // Between two signs: move straight from the end of this one into the start of the next.
        setFrame(transition(clip[clip.length - 1], next[0], (t - starts[i] - durations[i]) / gap));
      } else {
        setFrame(clip ? sampleClip(clip, Math.min(progress, 1) * (clip.length - 1)) : null);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [request?.key, run, slow]); // eslint-disable-line react-hooks/exhaustive-deps

  const items = request?.items ?? [];
  const current = index >= 0 && index < items.length ? items[index] : null;
  const showCard = current !== null && current.frames === null;
  const sentence = request ? sentenceType(request.text ?? "", request.items.map((it) => it.gloss)) : null;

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
          {use3d && !failed3d ? (
            <Fallback fallback={<AvatarCanvas frame={frame} label="Avatar performing the signs" />} onError={() => setFailed3d('The 3D avatar could not be loaded')}>
              <Suspense fallback={<AvatarCanvas frame={frame} label="Avatar performing the signs" />}>
                <Avatar3D frame={frame} label="Avatar performing the signs" onError={setFailed3d}
                  gloss={current?.frames ? current.gloss : null} sentence={sentence} />
              </Suspense>
            </Fallback>
          ) : <AvatarCanvas frame={frame} label="Avatar performing the signs" />}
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
        {use3d && failed3d && <p className="hint mt-2 text-center">{failed3d}. Showing the simple avatar instead.</p>}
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
