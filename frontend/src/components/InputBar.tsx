import { useEffect, useState, type FormEvent } from 'react';
import type { SpeechInput } from '../lib/speech';

interface Props {
  stt: SpeechInput;
  onSend: (text: string) => void;
}

/** The hearing person's reply: microphone (speech-to-text) or keyboard. */
export function InputBar({ stt, onSend }: Props) {
  const [text, setText] = useState('');
  const [listening, setListening] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => () => stt.stop(), [stt]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const t = text.trim();
    if (!t) return;
    onSend(t);
    setText('');
  };

  const toggleMic = () => {
    if (listening) { stt.stop(); return; }
    setError('');
    setListening(true);
    stt.start({
      onResult: (t, isFinal) => {
        if (isFinal && t) { onSend(t); setText(''); } else setText(t); // final speech is sent straight away
      },
      onEnd: () => setListening(false),
      onError: (m) => { setError(m); setListening(false); },
    });
  };

  return (
    <form onSubmit={submit} className="flex flex-col gap-2" aria-label="Reply from the hearing person">
      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={toggleMic} aria-pressed={listening}
                className={listening ? 'btn-danger' : 'btn-secondary'} disabled={!stt.supported}
                title={stt.supported ? undefined : 'Speech recognition is not available in this browser'}>
          {listening ? '■ Stop listening' : '🎤 Speak'}
        </button>
        <label className="sr-only" htmlFor="reply-text">Type the reply</label>
        <input id="reply-text" className="field min-w-0 flex-1" value={text} onChange={(e) => setText(e.target.value)}
               placeholder={listening ? 'Listening…' : 'Type a reply and press Enter'} autoComplete="off" />
        <button type="submit" className="btn-primary" disabled={!text.trim()}>Send ▶</button>
      </div>
      {listening && <p role="status" className="text-lg font-semibold text-green-300">Listening… speak now.</p>}
      {!stt.supported && <p className="text-base text-slate-300">Speech input needs Chrome or Edge. You can still type.</p>}
      {error && <p role="alert" className="rounded-xl bg-red-300 p-3 font-semibold text-slate-950">{error}</p>}
    </form>
  );
}
