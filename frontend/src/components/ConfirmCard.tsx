import { useState } from 'react';
import { glossToText } from '../config';
import { percent } from '../lib/util';
import type { RecognisedSign } from '../types';

interface Props {
  sign: RecognisedSign;
  vocabulary: string[];
  remaining: number;
  onConfirm: () => void;
  onChoose: (gloss: string) => void;
  onSkip: () => void;
}

/** Shown when confidence is low: nothing is added or spoken until the user confirms. */
export function ConfirmCard({ sign, vocabulary, remaining, onConfirm, onChoose, onSkip }: Props) {
  const [other, setOther] = useState('');
  const alternatives = sign.alternatives.slice(1);
  return (
    <div role="alertdialog" aria-labelledby="confirm-title" className="rounded-2xl border-4 border-yellow-300 bg-slate-900 p-4">
      <h3 id="confirm-title" className="text-2xl font-extrabold">Not sure. Did you sign “{glossToText(sign.gloss)}”?</h3>
      <p className="text-lg text-slate-200">Confidence {percent(sign.confidence)}. Nothing is spoken until you confirm.{remaining > 1 ? ` (${remaining - 1} more waiting)` : ''}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button className="btn-primary" onClick={onConfirm} autoFocus>✓ Yes, that’s right</button>
        {alternatives.map((a) => (
          <button key={a.gloss} className="btn-secondary" onClick={() => onChoose(a.gloss)}>
            No, “{glossToText(a.gloss)}” ({percent(a.confidence)})
          </button>
        ))}
        <button className="btn-secondary" onClick={onSkip}>✕ Ignore</button>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <label htmlFor="other-sign" className="text-lg font-semibold">Something else:</label>
        <select id="other-sign" className="field !w-auto" value={other} onChange={(e) => setOther(e.target.value)}>
          <option value="">Choose a sign…</option>
          {vocabulary.map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
        </select>
        <button className="btn-secondary" disabled={!other} onClick={() => onChoose(other)}>Use this</button>
      </div>
    </div>
  );
}
