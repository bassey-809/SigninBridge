import { useState } from 'react';
import type { Phrase, PhrasePack } from '../types';

interface Props {
  packs: PhrasePack[];
  onStaff: (phrase: Phrase) => void;   // hearing person's phrase -> avatar signs it
  onSigner: (phrase: Phrase) => void;  // Deaf user's phrase -> read aloud
}

/** Quick phrase buttons grouped by setting (hospital, bank...). */
export function PhrasePacks({ packs, onStaff, onSigner }: Props) {
  const [selected, setSelected] = useState(packs[0]?.id ?? '');
  const pack = packs.find((p) => p.id === selected) ?? packs[0];
  if (!pack) return <p className="hint">No phrase packs loaded.</p>;
  const staff = pack.phrases.filter((p) => p.side === 'staff');
  const signer = pack.phrases.filter((p) => p.side === 'signer');

  const list = (items: Phrase[], onPick: (p: Phrase) => void) => (
    items.length === 0 ? <p className="hint">No phrases yet.</p> : (
      <ul className="flex flex-col divide-y divide-line rounded border border-line">
        {items.map((p) => (
          <li key={p.id}>
            <button className="flex w-full flex-col items-start gap-0.5 px-3 py-2 text-left hover:bg-canvas sm:flex-row sm:items-center sm:justify-between sm:gap-3" onClick={() => onPick(p)}>
              <span>{p.text}</span>
              <span className="font-mono text-xs text-muted sm:text-right">{p.gloss}</span>
            </button>
          </li>
        ))}
      </ul>
    )
  );

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-semibold">Prepared phrases</h3>
        <div role="tablist" aria-label="Phrase packs" className="tabs border-b-0">
          {packs.map((p) => (
            <button key={p.id} role="tab" aria-selected={p.id === pack.id} onClick={() => setSelected(p.id)} className="tab">{p.name}</button>
          ))}
        </div>
      </div>
      <div className="grid gap-5 md:grid-cols-2" role="tabpanel" aria-label={pack.name}>
        <div>
          <h4 className="eyebrow mb-2">Staff says <span className="normal-case tracking-normal">· the avatar signs it</span></h4>
          {list(staff, onStaff)}
        </div>
        <div>
          <h4 className="eyebrow mb-2">Customer says <span className="normal-case tracking-normal">· read aloud</span></h4>
          {list(signer, onSigner)}
        </div>
      </div>
    </div>
  );
}
