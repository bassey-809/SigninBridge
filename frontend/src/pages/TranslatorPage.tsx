import { useCallback, useEffect, useMemo, useState } from 'react';
import { AvatarPanel, type PlayRequest } from '../components/AvatarPanel';
import { ConfirmCard } from '../components/ConfirmCard';
import { CorrectionDialog } from '../components/CorrectionDialog';
import { InputBar } from '../components/InputBar';
import { PhrasePacks } from '../components/PhrasePacks';
import { Transcript } from '../components/Transcript';
import { WebcamPanel } from '../components/WebcamPanel';
import { LOOKALIKE_MIN, LOOKALIKE_PAIRS, STARTER_VOCAB, UTTERANCE_IDLE_MS, glossToText } from '../config';
import { closeLookalike } from '../lib/recognizer';
import { useRecognizer, useSignRecognition } from '../hooks/useRecognizer';
import { api, withFrames } from '../lib/api';
import { planSigns, translateStaff } from '../lib/gloss';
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
  const model = useRecognizer(settings.vocabulary);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [utterance, setUtterance] = useState<RecognisedSign[]>([]);   // signs confirmed but not yet spoken
  const [pending, setPending] = useState<RecognisedSign[]>([]);       // low-confidence signs waiting for a yes/no
  const [play, setPlay] = useState<PlayRequest | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [fixing, setFixing] = useState<TranscriptEntry | null>(null);

  const vocabulary = useMemo(() => model.labels ?? STARTER_VOCAB.map((v) => v.gloss), [model.labels]);
  const allPhrases = useMemo(() => packs.flatMap((p) => p.phrases), [packs]);

  // ---- Direction 1: sign -> text + speech -----------------------------------------------------
  const sendCorrection = (sign: RecognisedSign, corrected: string) => {
    if (!settings.consent || corrected === sign.gloss) return;
    api.postCorrection({ predicted: sign.gloss, corrected, confidence: sign.confidence, frames: sign.sequence }).catch(() => { /* backend optional */ });
  };

  const handlePrediction = (predictions: Prediction[], sequence: number[][], ms: number) => {
    setLatency(Math.round(ms));
    const top = predictions[0];
    const lookalike = closeLookalike(predictions, LOOKALIKE_PAIRS, LOOKALIKE_MIN);
    const sign: RecognisedSign = { gloss: top.gloss, confidence: top.confidence, sequence, alternatives: predictions, lookalike };
    if (top.confidence >= settings.threshold && !lookalike) setUtterance((u) => [...u, sign]);
    else setPending((p) => [...p.slice(-2), sign]);   // ask before speaking
  };

  const recognition = useSignRecognition(model.recognizer, handlePrediction, settings.continuous);

  /** Show the rule-based sentence at once; if AI sentences are on, replace it with the AI wording when it arrives. */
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
    const { tokens, source } = await translateStaff(clean, allPhrases, library, settings.aiSentences, translator);
    // Download the motion of the signs in this sentence (and letters, for fingerspelling) before playing.
    const letters = tokens.flatMap((t) => [...t.gloss].map((ch) => `FS-${ch}`));
    const items = planSigns(tokens, await withFrames(library, [...tokens.map((t) => t.gloss), ...letters]));
    setTranscript((t) => [...t, { id: uid(), side: 'staff', text: clean, time: Date.now(), gloss: tokens.map((x) => x.gloss), items, source }]);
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
  const simulate = async (confidence: number) => {
    const lib = await withFrames(library, [demoGloss]);
    const others = vocabulary.filter((g) => g !== demoGloss).slice(0, 2);
    const preds: Prediction[] = [{ gloss: demoGloss, confidence }, ...others.map((g, i) => ({ gloss: g, confidence: (1 - confidence) / (i + 2) }))];
    handlePrediction(preds, lib[demoGloss]?.length ? lib[demoGloss] : Array.from({ length: 30 }, () => new Array<number>(180).fill(0)), 0);
  };

  const last = utterance[utterance.length - 1];
  const heldOut = model.meta?.heldOut?.[settings.vocabulary];

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl">Translator</h1>
          <p className="mt-1 max-w-3xl text-muted">The Deaf customer signs to the camera; the text is shown and read aloud. Staff reply by voice, keyboard or a prepared phrase, and the avatar signs it back.</p>
        </div>
        {model.meta?.metrics && (
          <dl className="flex gap-6 text-sm">
            <div><dt className="eyebrow">Vocabulary</dt><dd className="text-lg font-semibold">{vocabulary.length} signs</dd></div>
            {heldOut
              ? <div title={`Measured on ${heldOut.samples} recordings by ${heldOut.signers} people the model never saw in training`}>
                  <dt className="eyebrow">Accuracy, new signers</dt><dd className="text-lg font-semibold">{percent(heldOut.accuracy)}</dd></div>
              : <div><dt className="eyebrow">Test accuracy</dt><dd className="text-lg font-semibold">{percent(model.meta.metrics.test_accuracy)}</dd></div>}
          </dl>
        )}
      </div>

      {model.status === 'loading' && <p role="status" className="notice-info">Loading the sign recognition model…</p>}
      {model.status === 'missing' && (
        <div role="status" className="notice-warn">
          <p className="font-semibold">No trained sign recognition model is installed.</p>
          <p>The camera, avatar, phrases and speech all work. To recognise signs, record data on the <a href="#/collect">Data collection</a> page and run the training script (see the README). Until then, use the testing tools at the bottom of this page.</p>
        </div>
      )}
      {model.status === 'error' && <p role="alert" className="notice-error">Model problem: {model.message}</p>}
      {model.meta?.smokeTest && <p role="alert" className="notice-error">This model was trained on synthetic test data. It cannot recognise real signs.</p>}

      <div className="grid gap-6 lg:grid-cols-2">
        <WebcamPanel onFrame={recognition.onFrame} onActiveChange={(a) => { if (!a) recognition.reset(); }} showOverlay={settings.overlay} signing={recognition.signing}>
          <div className="flex-1 border-t border-line bg-canvas px-5 py-4" aria-live="polite" aria-label="What you signed">
            <p className="eyebrow">Translation</p>
            <p className="mt-1 min-h-[3rem] text-3xl font-semibold leading-snug">
              {utterance.length > 0 ? signsToText(utterance) : <span className="text-xl font-normal text-muted">Waiting for signs…</span>}
            </p>
            {last && (
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <span className="mr-auto text-sm text-muted">Last sign: <strong className="text-ink">{glossToText(last.gloss)}</strong> · {percent(last.confidence)} confidence</span>
                <button className="btn-secondary btn-sm" onClick={() => setUtterance([])}>Clear</button>
                <button className="btn-primary btn-sm" onClick={() => commitUtterance(utterance)}>Speak now</button>
              </div>
            )}
            {latency !== null && <p className="mt-2 text-xs text-muted">Last recognition took {latency} ms.</p>}
          </div>
        </WebcamPanel>

        <AvatarPanel request={play} use3d={settings.avatar3d} />
      </div>

      {pending.length > 0 && (
        <ConfirmCard sign={pending[0]} vocabulary={vocabulary} remaining={pending.length}
                     onConfirm={() => resolvePending(pending[0])}
                     onChoose={(gloss) => { const s = pending[0]; sendCorrection(s, gloss); resolvePending({ ...s, gloss, corrected: true }); }}
                     onSkip={() => resolvePending(null)} />
      )}

      <section aria-labelledby="convo-title" className="panel">
        <div className="panel-header">
          <h2 id="convo-title" className="panel-title">Conversation</h2>
          <span className="hint">Kept on this screen only. Nothing is saved.</span>
        </div>
        <div className="panel-body flex flex-col gap-5">
          <Transcript entries={transcript} onReplay={replay} onFix={setFixing} />
          <InputBar stt={stt} onSend={sendStaff} />
        </div>
        <div className="border-t border-line px-5 py-5">
          <PhrasePacks packs={packs} onStaff={(p) => void sendStaff(p.text)} onSigner={saySignerPhrase} />
        </div>
      </section>

      <details className="panel group">
        <summary className="cursor-pointer px-5 py-3 font-semibold text-ink">Testing tools <span className="font-normal text-muted">(simulate a recognised sign)</span></summary>
        <div className="flex flex-col gap-3 border-t border-line px-5 py-4">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="demo-sign" className="label">Sign</label>
            <select id="demo-sign" className="field !w-auto" value={demoGloss} onChange={(e) => setDemoGloss(e.target.value)}>
              {vocabulary.map((g) => <option key={g} value={g}>{glossToText(g)}</option>)}
            </select>
            <button className="btn-secondary" onClick={() => void simulate(0.92)}>Simulate 92% (speaks)</button>
            <button className="btn-secondary" onClick={() => void simulate(0.55)}>Simulate 55% (asks first)</button>
          </div>
          <p className="hint">For demonstrations without a camera. These are not real recognitions.</p>
        </div>
      </details>

      <CorrectionDialog entry={fixing} vocabulary={vocabulary} consent={settings.consent} onClose={() => setFixing(null)} onSubmit={submitCorrection} />
    </div>
  );
}
