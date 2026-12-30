import { useEffect, useRef } from 'react';
import { percent } from '../lib/util';
import type { TranscriptEntry } from '../types';

interface Props {
  entries: TranscriptEntry[];
  onReplay: (entry: TranscriptEntry) => void;
  onFix: (entry: TranscriptEntry) => void;
}

const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

/** Conversation log, newest at the bottom. Only kept in memory: closing the page erases it. */
export function Transcript({ entries, onReplay, onFix }: Props) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { end.current?.scrollIntoView({ block: 'nearest' }); }, [entries.length]);

  return (
    <div role="log" aria-label="Conversation" aria-live="polite" className="max-h-[28rem] min-h-[9rem] overflow-y-auto rounded border border-line">
      {entries.length === 0 && (
        <p className="flex min-h-[9rem] items-center justify-center p-6 text-center text-muted">No messages yet. Signed sentences and staff replies will be listed here.</p>
      )}
      <ol className="divide-y divide-line">
        {entries.map((e) => {
          const signer = e.side === 'signer';
          const lowest = e.signs && e.signs.length > 0 ? Math.min(...e.signs.map((s) => s.confidence)) : null;
          return (
            <li key={e.id} className={`flex gap-4 border-l-4 px-4 py-3 ${signer ? 'border-l-brand' : 'border-l-line-strong'}`}>
              <div className="min-w-0 flex-1">
                <p className="flex flex-wrap items-center gap-x-2 text-xs">
                  <span className="font-semibold uppercase tracking-wider text-ink">{signer ? 'Customer (signed)' : 'Staff'}</span>
                  <span className="text-muted">{clock(e.time)}</span>
                  {e.source === 'ai' && <span className="tag-neutral">{signer ? 'AI-worded' : 'AI-translated'}</span>}
                  {e.signs?.some((s) => s.corrected) && <span className="tag-neutral">Corrected</span>}
                </p>
                <p className="mt-0.5 text-xl leading-snug">{e.text}</p>
                {(e.gloss || lowest !== null) && (
                  <p className="mt-1 text-sm text-muted">
                    {e.gloss && <>{signer ? 'Signs' : 'Gloss'}: <span className="font-mono">{e.gloss.join(' ')}</span></>}
                    {lowest !== null && <> · lowest confidence {percent(lowest)}</>}
                  </p>
                )}
              </div>
              <div className="flex shrink-0 flex-col items-end gap-1 pt-4 sm:flex-row sm:items-start sm:gap-4">
                <button className="btn-link" onClick={() => onReplay(e)}>Replay<span className="sr-only"> {e.text}</span></button>
                {signer && e.signs && <button className="btn-link" onClick={() => onFix(e)}>Correct<span className="sr-only"> {e.text}</span></button>}
              </div>
            </li>
          );
        })}
      </ol>
      <div ref={end} />
    </div>
  );
}
