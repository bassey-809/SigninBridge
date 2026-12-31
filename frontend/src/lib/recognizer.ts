/**
 * Sign classifier running in the browser with TensorFlow.js.
 * Loads the model exported by training/train.py:
 *     public/models/signbridge/model.json (+ weight shards) and labels.json
 */
import * as tf from '@tensorflow/tfjs';
import { FEATURE_DIM, LABELS_URL, MODEL_URL, SEQ_LEN } from '../config';
import type { Prediction } from '../types';

export interface ModelMeta {
  version: number;
  language: string;
  labels: string[];
  seqLen: number;
  featureDim: number;
  arch?: string;
  trainedAt?: string;
  smokeTest?: boolean;
  metrics?: { test_accuracy: number; n_train: number; n_val: number; n_test: number };
  /** The hospital and bank signs used in "core" vocabulary mode. */
  core?: string[];
  /** Accuracy on recordings by signers kept out of training entirely (the honest figure), per vocabulary. */
  heldOut?: { extended?: HeldOut; core?: HeldOut };
}
export interface HeldOut { accuracy: number; samples: number; signers: number; confidentShare?: number; confidentAccuracy?: number }

/** Thrown when no trained model has been exported yet (the normal state on a fresh checkout). */
export class ModelMissingError extends Error {
  constructor() { super('No trained model found. Train one with training/train.py (see README).'); }
}

export class SignRecognizer {
  private model: tf.LayersModel | null = null;
  meta: ModelMeta | null = null;
  /** 1 for each label that may be answered, 0 for the others (null = all). */
  private mask: number[] | null = null;

  /** Only answer with these signs (null = every sign the model knows). Unknown names are ignored. */
  setVocabulary(allowed: string[] | null): void {
    const labels = this.meta?.labels ?? [];
    const keep = allowed ? labels.map((l) => (allowed.includes(l) ? 1 : 0)) : null;
    this.mask = keep && keep.some((k) => k) ? keep : null;
  }

  /** The signs that can currently be answered. */
  get activeLabels(): string[] {
    const labels = this.meta?.labels ?? [];
    return this.mask ? labels.filter((_, i) => this.mask![i]) : labels;
  }

  /** Apply the vocabulary: other signs get probability 0 and the rest are rescaled to sum to 1. */
  private restrict(p: number[]): number[] {
    const m = this.mask;
    if (!m) return p;
    const out = p.map((v, i) => v * m[i]);
    const sum = out.reduce((a, b) => a + b, 0);
    return sum > 0 ? out.map((v) => v / sum) : out;
  }

  async load(modelUrl = MODEL_URL, labelsUrl = LABELS_URL): Promise<void> {
    let meta: ModelMeta;
    try {
      const res = await fetch(labelsUrl);
      if (!res.ok) throw new ModelMissingError();
      // The Vite dev server answers unknown URLs with index.html, so parse defensively.
      meta = JSON.parse(await res.text()) as ModelMeta;
    } catch (e) {
      if (e instanceof ModelMissingError) throw e;
      throw new ModelMissingError();
    }
    if (meta.featureDim !== FEATURE_DIM || meta.seqLen !== SEQ_LEN) {
      throw new Error(`Model expects ${meta.seqLen}x${meta.featureDim} input but the app uses ${SEQ_LEN}x${FEATURE_DIM}. Retrain.`);
    }
    try { await tf.setBackend('webgl'); } catch { /* falls back to the default (cpu) backend */ }
    await tf.ready();
    const model = await tf.loadLayersModel(modelUrl);
    const outDim = (model.outputs[0].shape as (number | null)[])[1];
    if (outDim !== meta.labels.length) throw new Error(`Model has ${outDim} outputs but labels.json lists ${meta.labels.length}.`);
    this.model = model;
    this.meta = meta;
    this.predict(Array.from({ length: SEQ_LEN }, () => new Array<number>(FEATURE_DIM).fill(0))); // warm-up (compiles shaders)
  }

  get ready(): boolean { return this.model !== null; }

  /** Class probabilities (label order) for many sequences at once, used by continuous signing. */
  predictBatch(sequences: number[][][]): number[][] {
    if (!this.model) throw new Error('Model not loaded');
    const model = this.model, n = this.meta!.labels.length, out: number[][] = [];
    for (let i = 0; i < sequences.length; i += 256) {
      const chunk = sequences.slice(i, i + 256);
      const flat = tf.tidy(() => (model.predict(tf.tensor3d(chunk)) as tf.Tensor).dataSync() as Float32Array);
      for (let j = 0; j < chunk.length; j++) out.push(this.restrict(Array.from(flat.subarray(j * n, (j + 1) * n))));
    }
    return out;
  }

  /** @param sequence SEQ_LEN x FEATURE_DIM. Returns the top 3 guesses, best first. */
  predict(sequence: number[][]): Prediction[] {
    if (!this.model || !this.meta) throw new Error('Model not loaded');
    const model = this.model;
    const probs = tf.tidy(() => (model.predict(tf.tensor3d([sequence])) as tf.Tensor).dataSync() as Float32Array);
    return topK(this.restrict(Array.from(probs)), this.meta.labels, 3);
  }
}

/**
 * The look-alike sign to ask about, if the top guess is one of a known pair and its partner is close
 * behind (at least `min`). `predictions` is best-first, as predict() returns it.
 */
export function closeLookalike(predictions: Prediction[], pairs: [string, string][], min: number): string | undefined {
  const top = predictions[0]?.gloss;
  for (const [a, b] of pairs) {
    const partner = top === a ? b : top === b ? a : null;
    if (!partner) continue;
    const p = predictions.find((x) => x.gloss === partner);
    if (p && p.confidence >= min) return partner;
  }
  return undefined;
}

export function topK(probs: number[], labels: string[], k: number): Prediction[] {
  return probs
    .map((confidence, i) => ({ gloss: labels[i], confidence }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, k);
}
