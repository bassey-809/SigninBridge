import { useEffect, useRef, useState } from 'react';
import { LoopPlayer } from '../components/AvatarCanvas';
import { WebcamPanel } from '../components/WebcamPanel';
import { COUNTDOWN_S, FINGERSPELL_LABELS, GLOSS_PATTERN, LANGUAGE, RECORD_MS, STARTER_VOCAB, glossToText } from '../config';
import { api, type SampleIn } from '../lib/api';
import { EMPTY_FRAME, framesToSequence } from '../lib/features';
import { downloadJson, sleep } from '../lib/util';
import type { FeatureFrame } from '../types';

interface Props { backendOnline: boolean; refresh: () => void }

const newSession = () => `s-${new Date().toISOString().slice(0, 16).replace(/\D/g, '')}`;

/**
 * Phase 3: data-collection tool. Pick a sign, press "Record", and perform it N times.
 * Each recording is trimmed to the moment your hands are raised, resampled to 30 frames and saved as
 * numbers (landmarks), never video. These samples are what train.py learns from.
 */
export default function CollectPage({ backendOnline, refresh }: Props) {
  const [label, setLabel] = useState('HELLO');
  const [custom, setCustom] = useState('');
  const [signer, setSigner] = useState(() => localStorage.getItem('sb_signer') ?? 'signer1');
  const [session, setSession] = useState(newSession);
  const [repeats, setRepeats] = useState(20);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('Start the camera, choose a sign, then press Record.');
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [last, setLast] = useState<number[][] | null>(null);
  const [signing, setSigning] = useState(false);
  const [unsent, setUnsent] = useState(0);

  const buffer = useRef<FeatureFrame[] | null>(null);
  const abort = useRef<AbortController | null>(null);
  const unsentRef = useRef<SampleIn[]>([]);

  const gloss = (custom.trim() || label).toUpperCase();
  const valid = GLOSS_PATTERN.test(gloss);

  useEffect(() => { api.datasetSummary().then((s) => setCounts(s.labels)).catch(() => undefined); }, []);
  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => { localStorage.setItem('sb_signer', signer); }, [signer]);

  const recordOnce = async (signal: AbortSignal): Promise<number[][] | null> => {
    const frames: FeatureFrame[] = [];
    buffer.current = frames;
    await sleep(RECORD_MS, signal);
    buffer.current = null;
    return signal.aborted ? null : framesToSequence(frames);
  };

  const save = async (sequence: number[][]) => {
    const sample: SampleIn = { label: gloss, frames: sequence, signer: signer.slice(0, 40), session, language: LANGUAGE };
    try { await api.addSample(sample); }
    catch { unsentRef.current.push(sample); setUnsent(unsentRef.current.length); }
    setCounts((c) => ({ ...c, [gloss]: (c[gloss] ?? 0) + 1 }));
    setLast(sequence);
  };

  const run = async (n: number) => {
    if (!valid || busy) return;
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    let saved = 0;
    let attempts = 0;
    while (saved < n && attempts < n * 3 && !controller.signal.aborted) {
      attempts++;
      for (let c = COUNTDOWN_S; c > 0 && !controller.signal.aborted; c--) { setMessage(`Get ready to sign “${glossToText(gloss)}”… ${c}`); await sleep(1000, controller.signal); }
      setMessage(`SIGN NOW: “${glossToText(gloss)}”  (${saved + 1} of ${n})`);
      const seq = await recordOnce(controller.signal);
      if (controller.signal.aborted) break;
      if (!seq) { setMessage('No sign detected. Raise your hands to chest height, keep them in view, and try again.'); await sleep(1500, controller.signal); continue; }
      await save(seq);
      saved++;
      setMessage(`Saved ${saved} of ${n}.`);
      await sleep(700, controller.signal);
    }
    setMessage(controller.signal.aborted ? `Stopped after ${saved} saved.` : `Done: ${saved} samples saved for “${glossToText(gloss)}”.`);
    setBusy(false);
  };

  const useAsAvatar = async () => {
    if (!last) return;
    try { await api.putSign(gloss, last); refresh(); setMessage(`Saved as the avatar animation for ${gloss}.`); }
    catch (e) { setMessage(`Could not save the animation: ${e instanceof Error ? e.message : e}`); }
  };

  const target = repeats;
  const vocab = [...STARTER_VOCAB.map((v) => v.gloss), ...Object.keys(counts).filter((g) => !STARTER_VOCAB.some((v) => v.gloss === g) && !g.startsWith('FS-'))];

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-3xl">Data collection</h1>
        <p className="mt-1 max-w-3xl text-muted">Record examples of each sign to train the recogniser. Aim for <strong className="text-ink">30 or more</strong> examples per sign, across <strong className="text-ink">two or more sessions</strong> (different day, clothing, lighting and distance) and from <strong className="text-ink">more than one person</strong>. A model trained on one person in one session mostly recognises that person in that session.</p>
      </div>
      {!backendOnline && <p role="alert" className="notice-warn">The server is not reachable, so samples are kept in this page only. Use “Download unsent samples” before you leave, or start the server (see the README).</p>}

      <div className="grid gap-6 lg:grid-cols-2">
        <WebcamPanel onFrame={(f) => { buffer.current?.push(f ?? EMPTY_FRAME()); setSigning(!!f?.hands); }} showOverlay signing={signing} />

        <section className="panel flex flex-col" aria-labelledby="rec-title">
          <div className="panel-header"><h2 id="rec-title" className="panel-title">Recording</h2></div>
          <div className="panel-body flex flex-col gap-4">
            <label className="flex flex-col gap-1"><span className="label">Sign</span>
              <select className="field" value={label} onChange={(e) => { setLabel(e.target.value); setCustom(''); }} disabled={busy}>
                <optgroup label="Starter vocabulary">{STARTER_VOCAB.map((v) => <option key={v.gloss} value={v.gloss}>{v.gloss} ({v.text})</option>)}</optgroup>
                <optgroup label="Fingerspelling (avatar only)">{FINGERSPELL_LABELS.map((g) => <option key={g} value={g}>{g}</option>)}</optgroup>
              </select>
            </label>
            <label className="flex flex-col gap-1"><span className="label">Or a new sign name</span>
              <span className="hint">Capital letters, digits and hyphens.</span>
              <input className="field" value={custom} onChange={(e) => setCustom(e.target.value.toUpperCase())} placeholder="e.g. INJECTION" disabled={busy} />
            </label>
            {!valid && <p role="alert" className="text-sm font-semibold text-err">Sign names use A–Z, 0–9 and “-”, up to 40 characters.</p>}
            <div className="grid grid-cols-2 gap-3">
              <label className="flex flex-col gap-1"><span className="label">Signer name or code</span>
                <input className="field" value={signer} maxLength={40} onChange={(e) => setSigner(e.target.value)} disabled={busy} />
              </label>
              <label className="flex flex-col gap-1"><span className="label">Repeats</span>
                <input className="field" type="number" min={1} max={100} value={repeats} onChange={(e) => setRepeats(Math.max(1, Math.min(100, Number(e.target.value) || 1)))} disabled={busy} />
              </label>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="session-id" className="label">Session ID</label>
              <span className="hint">Change it when the day, clothing or lighting changes.</span>
              <div className="flex gap-2"><input id="session-id" className="field" value={session} maxLength={40} onChange={(e) => setSession(e.target.value)} disabled={busy} /><button className="btn-secondary" onClick={() => setSession(newSession())} disabled={busy}>New</button></div>
            </div>

            <div className="flex flex-wrap gap-2 border-t border-line pt-4">
              <button className="btn-primary" disabled={!valid || busy} onClick={() => void run(repeats)}>Record {repeats}</button>
              <button className="btn-secondary" disabled={!valid || busy} onClick={() => void run(1)}>Record 1</button>
              <button className="btn-danger" disabled={!busy} onClick={() => abort.current?.abort()}>Stop</button>
            </div>
            <p role="status" aria-live="polite" className={`rounded border px-4 py-3 text-lg font-semibold ${busy ? 'border-brand bg-brand-light' : 'border-line bg-canvas'}`}>{message}</p>

            {last && (
              <div className="flex flex-col items-start gap-2">
                <p className="label">Last recording (what the model will see)</p>
                <LoopPlayer frames={last} label="Replay of the last recorded sign" />
                <button className="btn-secondary" onClick={() => void useAsAvatar()} disabled={!backendOnline}>Use as the avatar animation for {gloss}</button>
              </div>
            )}
            {unsent > 0 && <button className="btn-secondary self-start" onClick={() => downloadJson('signbridge-unsent-samples.json', { samples: unsentRef.current })}>Download {unsent} unsent samples</button>}
          </div>
        </section>
      </div>

      <section className="panel" aria-labelledby="progress-title">
        <div className="panel-header">
          <h2 id="progress-title" className="panel-title">Progress</h2>
          <span className="hint">Target: {target} examples per sign</span>
        </div>
        <ul className="grid gap-x-6 gap-y-3 p-5 sm:grid-cols-2 lg:grid-cols-3">
          {vocab.map((g) => (
            <li key={g}>
              <div className="flex items-center justify-between gap-2 text-sm"><span className="font-mono font-semibold">{g}</span><span className="tabular-nums text-muted">{counts[g] ?? 0} / {target}</span></div>
              <progress className="mt-1" max={target} value={Math.min(counts[g] ?? 0, target)} aria-label={`${g} samples`} />
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
