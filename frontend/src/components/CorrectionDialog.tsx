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
        <form method="dialog" onSubmit={(e) => { e.preventDefault(); onSubmit(entry, glosses); }} className="flex flex-col gap-4">
          <h2 id="fix-title" className="text-2xl font-extrabold">Correct the translation</h2>
          <p className="text-lg">Choose what you really signed for each sign. You can also press “Replay” in the conversation to see what the camera captured.</p>
          {entry.signs?.map((s, i) => (
            <div key={i} className="flex flex-wrap items-center gap-2">
              <label htmlFor={`fix-${i}`} className="min-w-[10rem] text-lg font-semibold">Sign {i + 1} (was “{glossToText(s.gloss)}”, {percent(s.confidence)})</label>
              <select id={`fix-${i}`} className="field !w-auto" value={glosses[i] ?? s.gloss}
                      onChange={(e) => setGlosses((g) => g.map((v, k) => (k === i ? e.target.value : v)))}>
                {[...new Set([s.gloss, ...vocabulary])].map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
              </select>
            </div>
          ))}
          <p className="rounded-xl bg-slate-800 p-3 text-base">
            {consent
              ? 'Sharing is ON: changed signs are sent anonymously (landmark numbers only, no video, no name) to improve the system. You can turn this off in Settings.'
              : 'Sharing is OFF: your correction only changes the text on this screen. Nothing is sent. You can turn sharing on in Settings.'}
          </p>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn-primary">Save correction</button>
          </div>
        </form>
      )}
    </dialog>
  );
}
