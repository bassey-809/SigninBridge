/**
 * Speech input (speech-to-text) and output (text-to-speech) behind small interfaces,
 * so the browser Web Speech API can later be swapped for a cloud service.
 *
 * PRIVACY NOTE: in Chrome/Edge the browser's speech RECOGNITION sends microphone audio to the
 * browser vendor's servers. Speech SYNTHESIS (reading aloud) is local. Typing a reply avoids sending audio.
 */

export interface SpeechInput {
  readonly supported: boolean;
  start(handlers: { onResult: (text: string, isFinal: boolean) => void; onEnd: () => void; onError: (message: string) => void }): void;
  stop(): void;
}

export interface SpeechOutput {
  readonly supported: boolean;
  speak(text: string, rate?: number): void;
  cancel(): void;
}

// Minimal typing for the non-standard SpeechRecognition API.
interface RecognitionResultLike { isFinal: boolean; 0: { transcript: string } }
interface RecognitionEventLike { resultIndex: number; results: ArrayLike<RecognitionResultLike> }
interface RecognitionLike {
  lang: string; interimResults: boolean; continuous: boolean;
  onresult: ((e: RecognitionEventLike) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  start(): void; stop(): void;
}

const ERROR_TEXT: Record<string, string> = {
  'not-allowed': 'Microphone permission was denied.',
  'service-not-allowed': 'Speech recognition is blocked in this browser.',
  'no-speech': 'No speech was heard. Try again or type your reply.',
  'audio-capture': 'No microphone was found.',
  network: 'Speech recognition needs an internet connection in this browser. Type your reply instead.',
};

export class WebSpeechInput implements SpeechInput {
  private rec: RecognitionLike | null = null;
  private Ctor: (new () => RecognitionLike) | undefined;

  constructor(private lang = 'en-US') {
    const w = window as unknown as Record<string, unknown>;
    this.Ctor = (w.SpeechRecognition ?? w.webkitSpeechRecognition) as (new () => RecognitionLike) | undefined;
  }

  get supported(): boolean { return !!this.Ctor; }

  start({ onResult, onEnd, onError }: Parameters<SpeechInput['start']>[0]): void {
    if (!this.Ctor) { onError('Speech recognition is not supported in this browser. Use Chrome or Edge, or type your reply.'); onEnd(); return; }
    this.stop();
    const rec = new this.Ctor();
    rec.lang = this.lang;
    rec.interimResults = true;
    rec.continuous = false;
    rec.onresult = (e) => {
      let text = '';
      let final = false;
      for (let i = e.resultIndex; i < e.results.length; i++) { text += e.results[i][0].transcript; final = final || e.results[i].isFinal; }
      onResult(text.trim(), final);
    };
    rec.onerror = (e) => onError(ERROR_TEXT[e.error] ?? `Speech recognition error: ${e.error}`);
    rec.onend = () => { this.rec = null; onEnd(); };
    this.rec = rec;
    rec.start();
  }

  stop(): void { try { this.rec?.stop(); } catch { /* already stopped */ } }
}

export class WebSpeechOutput implements SpeechOutput {
  get supported(): boolean { return typeof window !== 'undefined' && 'speechSynthesis' in window; }

  speak(text: string, rate = 1): void {
    if (!this.supported || !text.trim()) return;
    window.speechSynthesis.cancel(); // never queue up stale sentences
    const u = new SpeechSynthesisUtterance(text);
    u.rate = rate;
    u.lang = 'en-US';
    window.speechSynthesis.speak(u);
  }

  cancel(): void { if (this.supported) window.speechSynthesis.cancel(); }
}
