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
    <form onSubmit={submit} className="flex flex-col gap-2" aria-label="Reply from staff">
      <label className="label" htmlFor="reply-text">Staff reply</label>
      <div className="flex flex-wrap gap-2">
        <input id="reply-text" className="field min-w-0 basis-full sm:basis-0 sm:flex-1" value={text} onChange={(e) => setText(e.target.value)}
               placeholder={listening ? 'Listening…' : 'Type a reply and press Enter'} autoComplete="off" />
        <button type="button" onClick={toggleMic} aria-pressed={listening}
                className={`${listening ? 'btn-danger' : 'btn-secondary'} flex-1 sm:flex-none`} disabled={!stt.supported}
                title={stt.supported ? undefined : 'Speech recognition is not available in this browser'}>
          {listening ? 'Stop listening' : 'Use microphone'}
        </button>
        <button type="submit" className="btn-primary flex-1 sm:flex-none" disabled={!text.trim()}>Sign it</button>
      </div>
      {listening && <p role="status" className="flex items-center gap-2 text-sm font-semibold text-ok"><span className="dot animate-pulse bg-ok" aria-hidden="true" />Listening. Speak now.</p>}
      {!stt.supported && <p className="hint">Speech input needs Chrome or Edge. Typing works in every browser.</p>}
      {error && <p role="alert" className="notice-error">{error}</p>}
    </form>
  );
}
