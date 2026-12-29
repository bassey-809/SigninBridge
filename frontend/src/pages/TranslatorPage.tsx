import { useCallback, useEffect, useMemo, useState } from 'react';
import { AvatarPanel, type PlayRequest } from '../components/AvatarPanel';
import { ConfirmCard } from '../components/ConfirmCard';
import { CorrectionDialog } from '../components/CorrectionDialog';
import { InputBar } from '../components/InputBar';
import { PhrasePacks } from '../components/PhrasePacks';
import { Transcript } from '../components/Transcript';
import { WebcamPanel } from '../components/WebcamPanel';
import { STARTER_VOCAB, UTTERANCE_IDLE_MS, glossToText } from '../config';
import { useRecognizer, useSignRecognition } from '../hooks/useRecognizer';
import { api } from '../lib/api';
import { planSigns } from '../lib/gloss';
import { buildSentence, ruleSentence } from '../lib/sentence';
import { stt, translator, tts } from '../lib/services';
import { percent, uid } from '../lib/util';
import type { Phrase, PhrasePack, PlayItem, Prediction, RecognisedSign, Settings, TranscriptEntry } from '../types';

interface Props {
  settings: Settings;
  packs: PhrasePack[];
  library: Record<string, number[][]>;
}

/** The sentence shown for a list of recognised signs, from the offline grammar rules (instant). */
export function signsToText(signs: RecognisedSign[]): string {
  return ruleSentence(signs.map((s) => s.gloss));
}

/** Main screen: Deaf user's signing on the left, avatar on the right, conversation underneath. */
export default function TranslatorPage({ settings, packs, library }: Props) {
  const model = useRecognizer();
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [utterance, setUtterance] = useState<RecognisedSign[]>([]);   // signs confirmed but not yet spoken
  const [pending, setPending] = useState<RecognisedSign[]>([]);       // low-confidence signs waiting for a yes/no
  const [play, setPlay] = useState<PlayRequest | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [fixing, setFixing] = useState<TranscriptEntry | null>(null);

  const vocabulary = useMemo(() => model.meta?.labels ?? STARTER_VOCAB.map((v) => v.gloss), [model.meta]);
  const allPhrases = useMemo(() => packs.flatMap((p) => p.phrases), [packs]);

  // ---- Direction 1: sign -> text + speech -----------------------------------------------------
  const sendCorrection = (sign: RecognisedSign, corrected: string) => {
    if (!settings.consent || corrected === sign.gloss) return;
    api.postCorrection({ predicted: sign.gloss, corrected, confidence: sign.confidence, frames: sign.sequence }).catch(() => { /* backend optional */ });
  };

  const handlePrediction = (predictions: Prediction[], sequence: number[][], ms: number) => {
    setLatency(Math.round(ms));
    const top = predictions[0];
    const sign: RecognisedSign = { gloss: top.gloss, confidence: top.confidence, sequence, alternatives: predictions };
    if (top.confidence >= settings.threshold) setUtterance((u) => [...u, sign]);
    else setPending((p) => [...p.slice(-2), sign]);   // ask before speaking
  };

  const recognition = useSignRecognition(model.recognizer, handlePrediction, settings.continuous);

  /** Show the rule-based sentence at once; if AI sentences are on, replace it with Claude's wording when it arrives. */
  const writeSentence = useCallback(async (id: string, signs: RecognisedSign[], speak: boolean) => {
    const glosses = signs.map((s) => s.gloss);
    const sentence = await buildSentence(glosses, settings.aiSentences);
    setTranscript((t) => t.map((e) => (e.id === id ? { ...e, text: sentence.text, source: sentence.source } : e)));
    if (speak && settings.speak) tts.speak(sentence.text, settings.rate);
  }, [settings.aiSentences, settings.speak, settings.rate]);

  const commitUtterance = useCallback((signs: RecognisedSign[]) => {
    if (signs.length === 0) return;
    const id = uid();
    const glosses = signs.map((s) => s.gloss);
    setTranscript((t) => [...t, { id, side: 'signer', text: ruleSentence(glosses), time: Date.now(), signs, gloss: glosses, source: 'rules' }]);
    setUtterance([]);
    void writeSentence(id, signs, true);
  }, [writeSentence]);

  // When the signer pauses, finish the sentence (unless a confirmation is still open).
  useEffect(() => {
    if (utterance.length === 0 || pending.length > 0) return;
    const id = setTimeout(() => commitUtterance(utterance), UTTERANCE_IDLE_MS);
    return () => clearTimeout(id);
  }, [utterance, pending.length, commitUtterance]);

  const resolvePending = (sign: RecognisedSign | null) => {
    setPending((p) => p.slice(1));
    if (sign) setUtterance((u) => [...u, sign]);
  };

  const submitCorrection = (entry: TranscriptEntry, glosses: string[]) => {
    const signs = (entry.signs ?? []).map((s, i) => {
      if (glosses[i] === undefined || glosses[i] === s.gloss) return s;
      sendCorrection(s, glosses[i]);
      return { ...s, gloss: glosses[i], corrected: true };
    });
    setTranscript((t) => t.map((e) => (e.id === entry.id ? { ...e, signs, gloss: signs.map((s) => s.gloss), text: signsToText(signs), source: 'rules' } : e)));
    void writeSentence(entry.id, signs, false);
    setFixing(null);
  };

  // ---- Direction 2: speech/text -> gloss -> avatar -----------------------------------------------
  const sendStaff = async (text: string) => {
    const clean = text.trim();
    if (!clean) return;
    const tokens = await translator.translate(clean, allPhrases);
    const items = planSigns(tokens, library);
    setTranscript((t) => [...t, { id: uid(), side: 'staff', text: clean, time: Date.now(), gloss: tokens.map((x) => x.gloss), items }]);
    setPlay({ key: Date.now(), items, text: clean });
  };

  const saySignerPhrase = (phrase: Phrase) => {
    setTranscript((t) => [...t, { id: uid(), side: 'signer', text: phrase.text, time: Date.now(), gloss: phrase.gloss.split(/\s+/) }]);
    if (settings.speak) tts.speak(phrase.text, settings.rate);
  };

  const replay = (entry: TranscriptEntry) => {
    const items: PlayItem[] = entry.side === 'staff' ? entry.items ?? []
      : (entry.signs ?? []).map((s) => ({ kind: 'sign' as const, gloss: s.gloss, caption: glossToText(s.gloss).toUpperCase(), frames: s.sequence }));
    setPlay({ key: Date.now(), items, text: entry.side === 'staff' ? entry.text : `${entry.text} (your recorded motion)` });
  };

  // ---- testing tools (simulate recognition without a model) --------------------------------------
  const [demoGloss, setDemoGloss] = useState('PAIN');
  const simulate = (confidence: number) => {
    const others = vocabulary.filter((g) => g !== demoGloss).slice(0, 2);
    const preds: Prediction[] = [{ gloss: demoGloss, confidence }, ...others.map((g, i) => ({ gloss: g, confidence: (1 - confidence) / (i + 2) }))];
    handlePrediction(preds, library[demoGloss] ?? Array.from({ length: 30 }, () => new Array<number>(180).fill(0)), 0);
  };

  return (
    <div className="flex flex-col gap-6">
      {model.status === 'loading' && <p role="status" className="card">Loading the sign recognition model…</p>}
      {model.status === 'missing' && (
        <div role="status" className="card border-yellow-300">
          <p className="text-xl font-bold">No trained sign-recognition model yet.</p>
          <p className="text-lg">The camera, landmarks, avatar, phrases and speech all work. To recognise signs: record data on the <a className="underline" href="#/collect">Collect</a> page, then run the training script (see README). Until then use “Testing tools” below.</p>
        </div>
      )}
      {model.status === 'error' && <p role="alert" className="rounded-xl bg-red-300 p-3 font-semibold text-slate-950">Model problem: {model.message}</p>}
      {model.meta?.smokeTest && <p role="alert" className="rounded-xl bg-red-300 p-3 font-semibold text-slate-950">This model was trained on synthetic test data. It cannot recognise real signs.</p>}

      <div className="grid gap-6 lg:grid-cols-2">
        <WebcamPanel onFrame={recognition.onFrame} onActiveChange={(a) => { if (!a) recognition.reset(); }} showOverlay={settings.overlay} signing={recognition.signing}>
          <div className="rounded-xl bg-slate-950 p-4" aria-live="polite" aria-label="What you signed">
            <p className="text-base font-bold uppercase tracking-wide text-slate-300">Translation</p>
            <p className="min-h-[4rem] text-5xl font-black leading-tight text-yellow-300">
              {utterance.length > 0 ? signsToText(utterance) : <span className="text-3xl font-semibold text-slate-400">Waiting for your signs…</span>}
            </p>
            {utterance.length > 0 && (
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <span className="chip">Last sign: {glossToText(utterance[utterance.length - 1].gloss)} · {percent(utterance[utterance.length - 1].confidence)}</span>
                <button className="btn-primary !min-h-[2.5rem]" onClick={() => commitUtterance(utterance)}>🔊 Speak now</button>
                <button className="btn-secondary !min-h-[2.5rem]" onClick={() => setUtterance([])}>Clear</button>
              </div>
            )}
            {latency !== null && <p className="mt-2 text-sm text-slate-400">Last recognition took {latency} ms{model.meta?.metrics ? ` · model test accuracy ${percent(model.meta.metrics.test_accuracy)} on ${model.meta.metrics.n_test} held-out samples` : ''}</p>}
          </div>
        </WebcamPanel>

        <AvatarPanel request={play} />
      </div>

      {pending.length > 0 && (
        <ConfirmCard sign={pending[0]} vocabulary={vocabulary} remaining={pending.length}
                     onConfirm={() => resolvePending(pending[0])}
                     onChoose={(gloss) => { const s = pending[0]; sendCorrection(s, gloss); resolvePending({ ...s, gloss, corrected: true }); }}
                     onSkip={() => resolvePending(null)} />
      )}

      <section aria-labelledby="convo-title" className="card flex flex-col gap-4">
        <h2 id="convo-title" className="text-2xl font-extrabold">Conversation</h2>
        <Transcript entries={transcript} onReplay={replay} onFix={setFixing} />
        <InputBar stt={stt} onSend={sendStaff} />
        <PhrasePacks packs={packs} onStaff={(p) => void sendStaff(p.text)} onSigner={saySignerPhrase} />
      </section>

      <details className="card">
        <summary className="cursor-pointer text-lg font-semibold">Testing tools (simulate a recognised sign)</summary>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <label htmlFor="demo-sign" className="text-lg">Sign:</label>
          <select id="demo-sign" className="field !w-auto" value={demoGloss} onChange={(e) => setDemoGloss(e.target.value)}>
            {vocabulary.map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
          </select>
          <button className="btn-secondary" onClick={() => simulate(0.92)}>Simulate 92% (speaks)</button>
          <button className="btn-secondary" onClick={() => simulate(0.55)}>Simulate 55% (asks first)</button>
        </div>
        <p className="mt-2 text-base text-slate-300">For demos and testing the screen before a model exists. These are not real recognitions.</p>
      </details>

      <CorrectionDialog entry={fixing} vocabulary={vocabulary} consent={settings.consent} onClose={() => setFixing(null)} onSubmit={submitCorrection} />
    </div>
  );
}
