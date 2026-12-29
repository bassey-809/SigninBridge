import { useEffect, useRef } from 'react';
import type { Settings } from '../types';
import { percent } from '../lib/util';

interface Props {
  open: boolean;
  settings: Settings;
  onChange: (patch: Partial<Settings>) => void;
  onClose: () => void;
}

export function SettingsDialog({ open, settings, onChange, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="settings-title">
      <div className="flex flex-col gap-5">
        <h2 id="settings-title" className="text-2xl font-extrabold">Settings</h2>

        <div>
          <label htmlFor="threshold" className="text-lg font-semibold">Ask me to confirm when confidence is below {percent(settings.threshold)}</label>
          <input id="threshold" type="range" min={0.5} max={0.95} step={0.05} value={settings.threshold} className="mt-2 w-full"
                 onChange={(e) => onChange({ threshold: Number(e.target.value) })} />
          <p className="text-base text-slate-300">Higher = safer (asks more often). Lower = faster.</p>
        </div>

        <label className="flex items-center gap-3 text-lg"><input type="checkbox" className="h-6 w-6" checked={settings.speak} onChange={(e) => onChange({ speak: e.target.checked })} /> Read recognised signs aloud</label>

        <div>
          <label htmlFor="rate" className="text-lg font-semibold">Speaking speed: {settings.rate.toFixed(1)}×</label>
          <input id="rate" type="range" min={0.6} max={1.4} step={0.1} value={settings.rate} className="mt-2 w-full" onChange={(e) => onChange({ rate: Number(e.target.value) })} />
        </div>

        <label className="flex items-center gap-3 text-lg"><input type="checkbox" className="h-6 w-6" checked={settings.overlay} onChange={(e) => onChange({ overlay: e.target.checked })} /> Show landmarks on the camera picture</label>

        <label className="flex items-start gap-3 text-lg"><input type="checkbox" className="mt-1 h-6 w-6" checked={settings.continuous} onChange={(e) => onChange({ continuous: e.target.checked })} /> <span>Continuous signing: read several signs in a row without lowering my hands between them. Turn off if you prefer to lower your hands after every sign.</span></label>

        <fieldset className="rounded-xl border border-slate-500 p-3">
          <legend className="px-2 text-lg font-semibold">AI sentences</legend>
          <label className="flex items-start gap-3 text-lg">
            <input type="checkbox" className="mt-1 h-6 w-6" checked={settings.aiSentences} onChange={(e) => onChange({ aiSentences: e.target.checked })} />
            <span>Ask the project’s server to turn my signs into natural English with AI (Claude). Only the sign words are sent (for example “PAIN WHERE”), never video or names. If the server has no AI set up, the app’s built-in grammar rules are used. Off by default.</span>
          </label>
        </fieldset>

        <fieldset className="rounded-xl border border-slate-500 p-3">
          <legend className="px-2 text-lg font-semibold">Help improve recognition</legend>
          <label className="flex items-start gap-3 text-lg">
            <input type="checkbox" className="mt-1 h-6 w-6" checked={settings.consent} onChange={(e) => onChange({ consent: e.target.checked })} />
            <span>When I correct a wrong sign, send that correction to the project’s server. Only hand/body/face landmark numbers and the correct word are sent. No video, no conversation text, no name. Off by default.</span>
          </label>
        </fieldset>

        <div className="flex justify-end"><button className="btn-primary" onClick={onClose}>Done</button></div>
      </div>
    </dialog>
  );
}
