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
  if (!pack) return <p className="text-lg">No phrase packs loaded.</p>;
  const staff = pack.phrases.filter((p) => p.side === 'staff');
  const signer = pack.phrases.filter((p) => p.side === 'signer');

  return (
    <div className="flex flex-col gap-3">
      <div role="tablist" aria-label="Phrase packs" className="flex flex-wrap gap-2">
        {packs.map((p) => (
          <button key={p.id} role="tab" aria-selected={p.id === pack.id} onClick={() => setSelected(p.id)}
                  className={p.id === pack.id ? 'btn-primary' : 'btn-secondary'}>{p.name}</button>
        ))}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <h3 className="mb-2 text-xl font-bold">Staff says <span className="font-normal text-slate-300">(avatar signs it)</span></h3>
          <div className="flex flex-wrap gap-2">
            {staff.length === 0 && <p className="text-slate-300">No phrases yet.</p>}
            {staff.map((p) => <button key={p.id} className="btn-secondary !justify-start text-left" onClick={() => onStaff(p)}>{p.text}</button>)}
          </div>
        </div>
        <div>
          <h3 className="mb-2 text-xl font-bold">I say <span className="font-normal text-slate-300">(read aloud)</span></h3>
          <div className="flex flex-wrap gap-2">
            {signer.length === 0 && <p className="text-slate-300">No phrases yet.</p>}
            {signer.map((p) => <button key={p.id} className="btn-secondary !justify-start text-left" onClick={() => onSigner(p)}>{p.text}</button>)}
          </div>
        </div>
      </div>
    </div>
  );
}
