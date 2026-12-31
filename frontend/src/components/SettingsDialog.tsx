import { useEffect, useRef, type ReactNode } from 'react';
import type { ServerStatus } from '../App';
import type { Settings } from '../types';
import { percent } from '../lib/util';

interface Props {
  open: boolean;
  settings: Settings;
  server: ServerStatus;
  onChange: (patch: Partial<Settings>) => void;
  onClose: () => void;
}

function Toggle({ id, checked, onChange, title, children }: { id: string; checked: boolean; onChange: (v: boolean) => void; title: string; children: ReactNode }) {
  return (
    <div className="flex items-start gap-3">
      <input id={id} type="checkbox" className="mt-0.5 h-5 w-5 shrink-0" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <label htmlFor={id}>
        <span className="block font-semibold">{title}</span>
        <span className="hint block">{children}</span>
      </label>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-4 border-t border-line pt-5 first:border-t-0 first:pt-0">
      <h3 className="eyebrow">{title}</h3>
      {children}
    </section>
  );
}

export function SettingsDialog({ open, settings, server, onChange, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="settings-title">
      <div className="flex items-center justify-between border-b border-line px-6 py-4">
        <h2 id="settings-title" className="text-xl">Settings</h2>
        <button type="button" className="btn-link" onClick={onClose}>Close</button>
      </div>

      <div className="flex max-h-[70vh] flex-col gap-5 overflow-y-auto px-6 py-5">
        <Section title="Recognition">
          <fieldset>
            <legend className="font-semibold">Sign vocabulary</legend>
            <div className="mt-2 flex flex-col gap-2">
              <label className="flex items-start gap-3">
                <input type="radio" name="vocabulary" className="mt-1" checked={settings.vocabulary === 'core'} onChange={() => onChange({ vocabulary: 'core' })} />
                <span><span className="font-semibold">Core: hospital and bank</span>
                  <span className="hint block">The 25 hospital and bank signs (hello, pain, doctor, medicine, money, you, how…). Right 94% of the time with people it has never seen. Recommended.</span></span>
              </label>
              <label className="flex items-start gap-3">
                <input type="radio" name="vocabulary" className="mt-1" checked={settings.vocabulary === 'extended'} onChange={() => onChange({ vocabulary: 'extended' })} />
                <span><span className="font-semibold">Extended: everyday signs</span>
                  <span className="hint block">About 265 everyday signs, including body parts, feelings, food and time words. Right 61% of the time with new people, so check before relying on it.</span></span>
              </label>
            </div>
          </fieldset>
          <div>
            <label htmlFor="threshold" className="font-semibold">Confirmation threshold: {percent(settings.threshold)}</label>
            <p className="hint">Signs recognised with less confidence than this are shown for confirmation before they are spoken. Higher is safer; lower is faster.</p>
            <input id="threshold" type="range" min={0.5} max={0.95} step={0.05} value={settings.threshold} className="mt-2 w-full"
                   onChange={(e) => onChange({ threshold: Number(e.target.value) })} />
          </div>
          <Toggle id="set-continuous" checked={settings.continuous} onChange={(v) => onChange({ continuous: v })} title="Continuous signing">
            Read several signs made in a row without lowering the hands between them. Turn off to lower the hands after every sign.
          </Toggle>
          <Toggle id="set-overlay" checked={settings.overlay} onChange={(v) => onChange({ overlay: v })} title="Show landmarks">
            Draw the detected hand, arm and face points over the camera picture.
          </Toggle>
        </Section>

        <Section title="Avatar">
          <Toggle id="set-avatar3d" checked={settings.avatar3d} onChange={(v) => onChange({ avatar3d: v })} title="Realistic 3D avatar">
            Show staff replies on a 3D human. Turn off on slow computers to use the simple 2D figure.
          </Toggle>
        </Section>

        <Section title="Speech">
          <Toggle id="set-speak" checked={settings.speak} onChange={(v) => onChange({ speak: v })} title="Read translations aloud">
            Speak each signed sentence using the browser’s built-in voice.
          </Toggle>
          <div>
            <label htmlFor="rate" className="font-semibold">Speaking rate: {settings.rate.toFixed(1)}×</label>
            <input id="rate" type="range" min={0.6} max={1.4} step={0.1} value={settings.rate} className="mt-2 w-full" onChange={(e) => onChange({ rate: Number(e.target.value) })} />
          </div>
        </Section>

        <Section title="AI wording and translation">
          <Toggle id="set-ai" checked={settings.aiSentences} onChange={(v) => onChange({ aiSentences: v })} title="Use AI for wording and translation">
            The server asks an AI model (Gemini or Claude) to turn recognised signs into natural English, and to translate staff replies into sign order using only the signs the avatar knows. Sent: the sign words (for example “PAIN WHERE”) and the staff member’s reply text; never video. Do not type patient names or details you would not share with the AI provider. Without AI, the built-in rules are used.
          </Toggle>
          <p className={server.aiProvider ? 'notice-ok' : 'notice-info'}>
            {server.aiProvider
              ? `Available on this server: ${server.aiProvider}.`
              : server.online
                ? 'This server has no AI key configured, so the built-in grammar rules are used.'
                : 'The server is not reachable, so the built-in grammar rules are used.'}
          </p>
        </Section>

        <Section title="Data sharing">
          <Toggle id="set-consent" checked={settings.consent} onChange={(v) => onChange({ consent: v })} title="Share corrections to improve recognition">
            When you correct a wrong sign, send the correction to the project’s server. Only landmark numbers and the correct word are sent; no video, conversation text or name. Off by default.
          </Toggle>
        </Section>
      </div>

      <div className="flex justify-end border-t border-line px-6 py-4">
        <button type="button" className="btn-primary" onClick={onClose}>Done</button>
      </div>
    </dialog>
  );
}
