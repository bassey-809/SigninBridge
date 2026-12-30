import { useEffect, useRef, useState } from 'react';
import { glossToText } from '../config';
import { percent } from '../lib/util';
import type { TranscriptEntry } from '../types';

interface Props {
  entry: TranscriptEntry | null;
  vocabulary: string[];
  consent: boolean;
  onClose: () => void;
  onSubmit: (entry: TranscriptEntry, glosses: string[]) => void;
}

/** Fix a wrong translation. If the user consented in Settings, the correction (and the motion) is sent anonymously for retraining. */
export function CorrectionDialog({ entry, vocabulary, consent, onClose, onSubmit }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const [glosses, setGlosses] = useState<string[]>([]);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (entry) { setGlosses(entry.signs?.map((s) => s.gloss) ?? []); if (!d.open) d.showModal(); }
    else if (d.open) d.close();
  }, [entry]);

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="fix-title">
      {entry && (
        <form method="dialog" onSubmit={(e) => { e.preventDefault(); onSubmit(entry, glosses); }}>
          <div className="flex items-center justify-between border-b border-line px-6 py-4">
            <h2 id="fix-title" className="text-xl">Correct the translation</h2>
            <button type="button" className="btn-link" onClick={onClose}>Close</button>
          </div>
          <div className="flex flex-col gap-4 px-6 py-5">
            <p className="text-muted">Choose the sign you actually made for each position. Use “Replay” in the conversation to see what the camera captured.</p>
            {entry.signs?.map((s, i) => (
              <div key={i} className="flex flex-col gap-1">
                <label htmlFor={`fix-${i}`} className="label">Sign {i + 1} <span className="font-normal text-muted">· recognised as “{glossToText(s.gloss)}”, {percent(s.confidence)}</span></label>
                <select id={`fix-${i}`} className="field" value={glosses[i] ?? s.gloss}
                        onChange={(e) => setGlosses((g) => g.map((v, k) => (k === i ? e.target.value : v)))}>
                  {[...new Set([s.gloss, ...vocabulary])].map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
                </select>
              </div>
            ))}
            <p className="notice-info">
              {consent
                ? 'Sharing is on: changed signs are sent anonymously (landmark numbers only; no video or name) to improve recognition. You can turn this off in Settings.'
                : 'Sharing is off: the correction only changes the text on this screen. Nothing is sent. You can turn sharing on in Settings.'}
            </p>
          </div>
          <div className="flex justify-end gap-2 border-t border-line px-6 py-4">
            <button type="button" className="btn-secondary" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn-primary">Save correction</button>
          </div>
        </form>
      )}
    </dialog>
  );
}
