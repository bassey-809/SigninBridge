import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ModelMissingError, SignRecognizer, topK, type ModelMeta } from '../lib/recognizer';
import { decodeContinuous } from '../lib/continuous';
import { CONTINUOUS_MAX_FRAMES, END_GAP_FRAMES, MAX_SIGN_FRAMES, type Vocabulary } from '../config';
import { SignSegmenter } from '../lib/segmenter';
import { framesToSequence } from '../lib/features';
import type { FeatureFrame, Prediction } from '../types';

export type ModelStatus = 'loading' | 'ready' | 'missing' | 'error';

/** Loads the TensorFlow.js model once when the page opens. */
export function useRecognizer(vocabulary: Vocabulary = 'core') {
  const [status, setStatus] = useState<ModelStatus>('loading');
  const [message, setMessage] = useState('');
  const [recognizer, setRecognizer] = useState<SignRecognizer | null>(null);
  const [meta, setMeta] = useState<ModelMeta | null>(null);

  useEffect(() => {
    let cancelled = false;
    const r = new SignRecognizer();
    r.load()
      .then(() => { if (cancelled) return; setRecognizer(r); setMeta(r.meta); setStatus('ready'); })
      .catch((e: unknown) => {
        if (cancelled) return;
        if (e instanceof ModelMissingError) setStatus('missing');
        else { setStatus('error'); setMessage(e instanceof Error ? e.message : String(e)); }
      });
    return () => { cancelled = true; };
  }, []);

  // Switching vocabulary only changes which signs may be answered; the model stays loaded.
  const labels = useMemo(() => {
    recognizer?.setVocabulary(vocabulary === 'core' ? meta?.core ?? null : null);
    return recognizer?.activeLabels ?? null;
  }, [recognizer, meta, vocabulary]);

  return { status, message, recognizer, meta, labels };
}

/**
 * Glue between the frame stream and the classifier:
 * frames -> segmenter (finds where the hands go up and come down) -> model -> onPrediction.
 *
 * continuous=true: one run of hands-up frames may hold several signs made without a pause
 * (HELLO NAME WHAT); lib/continuous.ts splits it and onPrediction is called once per sign, in order.
 * continuous=false: every run is one sign (the signer drops the hands between signs).
 */
export function useSignRecognition(
  recognizer: SignRecognizer | null,
  onPrediction: (predictions: Prediction[], sequence: number[][], ms: number) => void,
  continuous = true,
) {
  const segmenter = useRef(new SignSegmenter(END_GAP_FRAMES, continuous ? CONTINUOUS_MAX_FRAMES : MAX_SIGN_FRAMES));
  useEffect(() => {
    segmenter.current = new SignSegmenter(END_GAP_FRAMES, continuous ? CONTINUOUS_MAX_FRAMES : MAX_SIGN_FRAMES);
  }, [continuous]);
  const continuousRef = useRef(continuous);
  continuousRef.current = continuous;
  const [signing, setSigning] = useState(false);
  const recRef = useRef(recognizer);
  recRef.current = recognizer;
  const cbRef = useRef(onPrediction);
  cbRef.current = onPrediction;

  const onFrame = useCallback((feature: FeatureFrame | null) => {
    const segment = segmenter.current.push(feature);
    setSigning(segmenter.current.isActive);
    const rec = recRef.current;
    if (!segment || !rec) return;
    const t0 = performance.now();
    if (continuousRef.current && rec.meta) {
      const labels = rec.meta.labels;
      const signs = decodeContinuous(segment, (seqs) => rec.predictBatch(seqs));
      const ms = performance.now() - t0;
      for (const s of signs) cbRef.current(topK(s.probs, labels, 3), s.sequence, ms);
      return;
    }
    const sequence = framesToSequence(segment);
    if (!sequence) return; // too short to be a sign
    const predictions = rec.predict(sequence);
    cbRef.current(predictions, sequence, performance.now() - t0);
  }, []);

  const reset = useCallback(() => { segmenter.current.reset(); setSigning(false); }, []);
  return { onFrame, signing, reset };
}
