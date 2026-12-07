import { useCallback, useEffect, useRef, useState } from 'react';
import { ModelMissingError, SignRecognizer, type ModelMeta } from '../lib/recognizer';
import { SignSegmenter } from '../lib/segmenter';
import { framesToSequence } from '../lib/features';
import type { FeatureFrame, Prediction } from '../types';

export type ModelStatus = 'loading' | 'ready' | 'missing' | 'error';

/** Loads the TensorFlow.js model once when the page opens. */
export function useRecognizer() {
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

  return { status, message, recognizer, meta };
}

/**
 * Glue between the frame stream and the classifier:
 * frames -> segmenter (finds where a sign starts/ends) -> trim + resample -> model -> onPrediction.
 */
export function useSignRecognition(
  recognizer: SignRecognizer | null,
  onPrediction: (predictions: Prediction[], sequence: number[][], ms: number) => void,
) {
  const segmenter = useRef(new SignSegmenter());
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
    const sequence = framesToSequence(segment);
    if (!sequence) return; // too short to be a sign
    const t0 = performance.now();
    const predictions = rec.predict(sequence);
    cbRef.current(predictions, sequence, performance.now() - t0);
  }, []);

  const reset = useCallback(() => { segmenter.current.reset(); setSigning(false); }, []);
  return { onFrame, signing, reset };
}
