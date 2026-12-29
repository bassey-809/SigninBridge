import { useEffect, useRef } from 'react';
import { percent } from '../lib/util';
import type { TranscriptEntry } from '../types';

interface Props {
  entries: TranscriptEntry[];
  onReplay: (entry: TranscriptEntry) => void;
  onFix: (entry: TranscriptEntry) => void;
}

/** Chat-style conversation log. Only kept in memory: closing the page erases it. */
export function Transcript({ entries, onReplay, onFix }: Props) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { end.current?.scrollIntoView({ block: 'nearest' }); }, [entries.length]);

  return (
    <div role="log" aria-label="Conversation" aria-live="polite" className="flex max-h-[26rem] min-h-[10rem] flex-col gap-3 overflow-y-auto rounded-xl bg-slate-950 p-3">
      {entries.length === 0 && <p className="m-auto text-center text-xl text-slate-300">The conversation will appear here. Nothing is saved when you close the page.</p>}
      {entries.map((e) => {
        const signer = e.side === 'signer';
        const lowest = e.signs && e.signs.length > 0 ? Math.min(...e.signs.map((s) => s.confidence)) : null;
        return (
          <article key={e.id} className={`max-w-[92%] rounded-2xl p-4 ${signer ? 'self-start bg-sky-200 text-slate-950' : 'self-end bg-yellow-200 text-slate-950'}`}>
            <p className="text-base font-bold uppercase tracking-wide">{signer ? 'Deaf user (signed)' : 'Hearing person'}</p>
            <p className="text-3xl font-bold leading-snug">{e.text}</p>
            {e.gloss && <p className="mt-1 text-lg font-semibold">{signer ? 'Signs' : 'Gloss'}: {e.gloss.join(' ')}{signer && e.source === 'ai' ? ' · worded by AI' : ''}</p>}
            {lowest !== null && <p className="mt-1 text-base">Lowest confidence: {percent(lowest)}{e.signs?.some((s) => s.corrected) ? ' · corrected' : ''}</p>}
            <div className="mt-2 flex flex-wrap gap-2">
              <button className="btn-secondary !min-h-[2.5rem] !bg-white !text-slate-950" onClick={() => onReplay(e)}>↻ Replay sign{signer && e.signs && e.signs.length > 1 ? 's' : ''}</button>
              {signer && e.signs && <button className="btn-secondary !min-h-[2.5rem] !bg-white !text-slate-950" onClick={() => onFix(e)}>✎ Correct</button>}
            </div>
          </article>
        );
      })}
      <div ref={end} />
    </div>
  );
}
