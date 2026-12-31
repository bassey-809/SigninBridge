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
    <div role="alertdialog" aria-labelledby="confirm-title" aria-describedby="confirm-desc" className="panel border-l-4 border-l-warn-line">
      <div className="flex flex-col gap-4 p-5">
        <div>
          <p className="eyebrow text-warn">Please confirm</p>
          <h2 id="confirm-title" className="mt-1 text-xl">Did you sign “{glossToText(sign.gloss)}”?</h2>
          <p id="confirm-desc" className="hint mt-1">
            {sign.lookalike
              ? `“${glossToText(sign.gloss)}” and “${glossToText(sign.lookalike)}” look alike to the camera.`
              : `Recognised with ${percent(sign.confidence)} confidence.`} Nothing is spoken until you confirm.{remaining > 1 ? ` ${remaining - 1} more waiting.` : ''}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-primary" onClick={onConfirm} autoFocus>Yes, that’s right</button>
          {alternatives.map((a) => (
            <button key={a.gloss} className="btn-secondary" onClick={() => onChoose(a.gloss)}>
              No, “{glossToText(a.gloss)}” ({percent(a.confidence)})
            </button>
          ))}
          <button className="btn-secondary" onClick={onSkip}>Ignore</button>
        </div>
        <div className="flex flex-wrap items-center gap-2 border-t border-line pt-4">
          <label htmlFor="other-sign" className="label">Something else</label>
          <select id="other-sign" className="field !w-auto" value={other} onChange={(e) => setOther(e.target.value)}>
            <option value="">Choose a sign…</option>
            {vocabulary.map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
          </select>
          <button className="btn-secondary" disabled={!other} onClick={() => onChoose(other)}>Use this sign</button>
        </div>
      </div>
    </div>
  );
}
