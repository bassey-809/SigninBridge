import { useCallback, useEffect, useState } from 'react';
import { LoopPlayer } from '../components/AvatarCanvas';
import { FEATURE_DIM, GLOSS_PATTERN, SEQ_LEN } from '../config';
import { api, getAdminToken, setAdminToken, type CorrectionSummary, type SignSummary } from '../lib/api';
import { percent } from '../lib/util';
import type { Phrase, PhrasePack } from '../types';

interface Props { backendOnline: boolean; packs: PhrasePack[]; refresh: () => void }
type Tab = 'packs' | 'signs' | 'corrections' | 'dataset';

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 30);

/** Simple admin page: phrase packs, sign library, corrections review, dataset counts. */
export default function AdminPage({ backendOnline, packs, refresh }: Props) {
  const [tab, setTab] = useState<Tab>('packs');
  const [token, setToken] = useState(getAdminToken());
  const [msg, setMsg] = useState('');

  const guard = async (action: () => Promise<unknown>, ok: string) => {
    try { await action(); setMsg(ok); }
    catch (e) { setMsg(`Error: ${e instanceof Error ? e.message : String(e)}`); }
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl">Administration</h1>
          <p className="mt-1 max-w-3xl text-muted">Manage phrase packs, the avatar’s sign library, user corrections and the training dataset.</p>
        </div>
        <div className="flex flex-col gap-1">
          <label htmlFor="admin-token" className="label">Admin token</label>
          <input id="admin-token" type="password" className="field !w-64" value={token} autoComplete="off" aria-describedby="admin-token-hint" onChange={(e) => { setToken(e.target.value); setAdminToken(e.target.value); }} />
          <span id="admin-token-hint" className="hint">Required when the server sets SIGNBRIDGE_ADMIN_TOKEN.</span>
        </div>
      </div>
      {!backendOnline && <p role="alert" className="notice-warn">The server is not reachable, so nothing can be edited. Start it with <code>uvicorn app.main:app --reload --port 8000</code>.</p>}
      <div role="tablist" aria-label="Administration sections" className="tabs">
        {([['packs', 'Phrase packs'], ['signs', 'Sign library'], ['corrections', 'Corrections'], ['dataset', 'Dataset']] as [Tab, string][]).map(([id, name]) => (
          <button key={id} role="tab" aria-selected={tab === id} className="tab" onClick={() => { setTab(id); setMsg(''); }}>{name}</button>
        ))}
      </div>
      {msg && <p role="status" className={msg.startsWith('Error') ? 'notice-error' : 'notice-ok'}>{msg}</p>}

      {backendOnline && tab === 'packs' && <PacksTab packs={packs} refresh={refresh} guard={guard} />}
      {backendOnline && tab === 'signs' && <SignsTab refresh={refresh} guard={guard} />}
      {backendOnline && tab === 'corrections' && <CorrectionsTab guard={guard} />}
      {backendOnline && tab === 'dataset' && <DatasetTab />}
    </div>
  );
}

type Guard = (action: () => Promise<unknown>, ok: string) => Promise<void>;

// ------------------------------------------------------------------------------------ phrase packs
function PacksTab({ packs, refresh, guard }: { packs: PhrasePack[]; refresh: () => void; guard: Guard }) {
  const [id, setId] = useState(packs[0]?.id ?? '');
  const [draft, setDraft] = useState<PhrasePack | null>(null);
  const [newName, setNewName] = useState('');

  useEffect(() => { setDraft(packs.find((p) => p.id === id) ? structuredClone(packs.find((p) => p.id === id)!) : null); }, [id, packs]);

  const setPhrase = (i: number, patch: Partial<Phrase>) => setDraft((d) => d && { ...d, phrases: d.phrases.map((p, k) => (k === i ? { ...p, ...patch } : p)) });

  return (
    <section className="card flex flex-col gap-4" aria-labelledby="packs-title">
      <h2 id="packs-title" className="text-xl">Phrase packs</h2>
      <div className="flex flex-wrap items-center gap-2">
        <select className="field !w-auto" value={id} onChange={(e) => setId(e.target.value)} aria-label="Choose a pack">
          {packs.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        <input className="field !w-56" placeholder="New pack name" value={newName} onChange={(e) => setNewName(e.target.value)} aria-label="New pack name" />
        <button className="btn-secondary" disabled={!slug(newName)} onClick={() => guard(async () => { const pid = slug(newName); await api.putPack({ id: pid, name: newName.trim(), phrases: [] }); refresh(); setId(pid); setNewName(''); }, 'Pack created.')}>Add pack</button>
      </div>

      {draft && (
        <>
          <label className="flex flex-wrap items-center gap-2 label">Pack name
            <input className="field !w-64" value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
          </label>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-line text-xs uppercase tracking-wider text-muted"><tr><th className="p-2 font-semibold">English text</th><th className="p-2 font-semibold">Sign gloss (capitals)</th><th className="p-2 font-semibold">Who</th><th className="p-2"><span className="sr-only">Remove</span></th></tr></thead>
              <tbody>
                {draft.phrases.map((p, i) => (
                  <tr key={p.id}>
                    <td className="p-1"><input className="field" aria-label={`Text ${i + 1}`} value={p.text} onChange={(e) => setPhrase(i, { text: e.target.value })} /></td>
                    <td className="p-1"><input className="field" aria-label={`Gloss ${i + 1}`} value={p.gloss} onChange={(e) => setPhrase(i, { gloss: e.target.value.toUpperCase() })} /></td>
                    <td className="p-1"><select className="field" aria-label={`Side ${i + 1}`} value={p.side} onChange={(e) => setPhrase(i, { side: e.target.value as Phrase['side'] })}><option value="staff">Staff (avatar)</option><option value="signer">Deaf user (spoken)</option></select></td>
                    <td className="p-1"><button className="btn-danger btn-sm" onClick={() => setDraft({ ...draft, phrases: draft.phrases.filter((_, k) => k !== i) })} aria-label={`Remove phrase ${i + 1}`}>Remove</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap gap-2">
            <button className="btn-secondary" onClick={() => setDraft({ ...draft, phrases: [...draft.phrases, { id: `p-${Date.now().toString(36)}`, text: '', gloss: '', side: 'staff' }] })}>Add phrase</button>
            <button className="btn-primary" onClick={() => guard(async () => {
              const clean = { ...draft, phrases: draft.phrases.filter((p) => p.text.trim() && p.gloss.trim()).map((p) => ({ ...p, text: p.text.trim(), gloss: p.gloss.trim().replace(/\s+/g, ' ') })) };
              await api.putPack(clean); refresh();
            }, 'Pack saved.')}>Save pack</button>
            <button className="btn-danger" onClick={() => { if (window.confirm(`Delete the pack “${draft.name}”?`)) void guard(async () => { await api.deletePack(draft.id); refresh(); setId(''); }, 'Pack deleted.'); }}>Delete pack</button>
          </div>
          <p className="hint">Gloss lines should be written or checked by a fluent signer or a certified interpreter.</p>
        </>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------ sign library
function SignsTab({ refresh, guard }: { refresh: () => void; guard: Guard }) {
  const [signs, setSigns] = useState<SignSummary[]>([]);
  const [preview, setPreview] = useState<{ gloss: string; frames: number[][] } | null>(null);
  const load = useCallback(() => { api.listSigns().then(setSigns).catch(() => setSigns([])); }, []);
  useEffect(load, [load]);

  const importFile = async (file: File) => {
    const data = JSON.parse(await file.text()) as { gloss?: unknown; frames?: unknown };
    const frames = data.frames as number[][];
    if (typeof data.gloss !== 'string' || !GLOSS_PATTERN.test(data.gloss)) throw new Error('JSON needs a "gloss" like "PAIN".');
    if (!Array.isArray(frames) || frames.length !== SEQ_LEN || frames.some((f) => !Array.isArray(f) || f.length !== FEATURE_DIM)) throw new Error(`"frames" must be ${SEQ_LEN} frames of ${FEATURE_DIM} numbers.`);
    await api.putSign(data.gloss, frames);
    refresh(); load();
  };

  return (
    <section className="card flex flex-col gap-4" aria-labelledby="signs-title">
      <h2 id="signs-title" className="text-xl">Sign motion library</h2>
      <p className="text-muted">Each entry is the avatar’s animation for one sign. Add signs by recording them on the <a href="#/collect">Data collection</a> page (“Use as the avatar animation”), or import a JSON file {'{ "gloss": "PAIN", "frames": [...] }'}.</p>
      <label className="flex flex-wrap items-center gap-2 label">Import sign JSON
        <input type="file" accept="application/json" className="field !w-auto" onChange={(e) => { const f = e.target.files?.[0]; if (f) void guard(() => importFile(f), 'Sign imported.'); e.target.value = ''; }} />
      </label>
      {signs.length === 0 && <p className="text-muted">No signs in the library yet. The avatar shows caption cards and fingerspelling until you add some.</p>}
      <ul className="grid divide-y divide-line rounded border border-line">
        {signs.map((s) => (
          <li key={s.gloss} className="flex items-center justify-between gap-2 px-3 py-2">
            <span className="font-mono font-semibold">{s.gloss}</span>
            <span className="flex gap-2">
              <button className="btn-secondary btn-sm" onClick={() => void guard(async () => setPreview({ gloss: s.gloss, frames: (await api.getSign(s.gloss)).frames }), `Previewing ${s.gloss}.`)}>Preview</button>
              <button className="btn-danger btn-sm" onClick={() => { if (window.confirm(`Delete ${s.gloss}?`)) void guard(async () => { await api.deleteSign(s.gloss); refresh(); load(); setPreview(null); }, `${s.gloss} deleted.`); }}>Delete</button>
            </span>
          </li>
        ))}
      </ul>
      {preview && <LoopPlayer frames={preview.frames} label={`Preview of ${preview.gloss}`} />}
    </section>
  );
}

// ------------------------------------------------------------------------------------ corrections
function CorrectionsTab({ guard }: { guard: Guard }) {
  const [items, setItems] = useState<CorrectionSummary[]>([]);
  const load = useCallback(() => { api.listCorrections().then(setItems).catch(() => setItems([])); }, []);
  useEffect(load, [load]);

  return (
    <section className="card flex flex-col gap-3" aria-labelledby="corr-title">
      <h2 id="corr-title" className="text-xl">Corrections <span className="font-normal text-muted">(shared with consent)</span></h2>
      <p className="text-muted">Each row is a user telling us the system was wrong. “Add to dataset” turns it into a labelled training example. Review it first: users can be mistaken.</p>
      {items.length === 0 && <p className="text-muted">No corrections yet.</p>}
      <ul className="flex flex-col divide-y divide-line rounded border border-line">
        {items.map((c) => (
          <li key={c.id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm">
            <span><strong>{c.predicted ?? '?'}</strong> → <strong>{c.corrected}</strong> · model was {percent(c.confidence)} sure · {new Date(c.createdAt).toLocaleString()}{c.promoted ? ' · added' : ''}{!c.hasFrames ? ' · no motion' : ''}</span>
            <span className="flex gap-2">
              <button className="btn-primary btn-sm" disabled={!c.hasFrames || c.promoted} onClick={() => void guard(async () => { await api.promoteCorrection(c.id); load(); }, 'Added to the dataset.')}>Add to dataset</button>
              <button className="btn-danger btn-sm" onClick={() => void guard(async () => { await api.deleteCorrection(c.id); load(); }, 'Deleted.')}>Delete</button>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

// ------------------------------------------------------------------------------------ dataset
function DatasetTab() {
  const [summary, setSummary] = useState<{ total: number; labels: Record<string, number> } | null>(null);
  useEffect(() => { api.datasetSummary().then(setSummary).catch(() => setSummary(null)); }, []);
  return (
    <section className="card flex flex-col gap-3" aria-labelledby="ds-title">
      <h2 id="ds-title" className="text-xl">Dataset</h2>
      {!summary ? <p className="text-muted">Loading…</p> : (
        <>
          <p className="text-muted">{summary.total} samples in total. Train with <code>python train.py</code> (see README).</p>
          <ul className="grid gap-x-6 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(summary.labels).map(([g, n]) => <li key={g} className="flex justify-between border-b border-line py-1.5 text-sm"><span className="font-mono font-semibold">{g}</span><span className="tabular-nums text-muted">{n}</span></li>)}
          </ul>
        </>
      )}
    </section>
  );
}
