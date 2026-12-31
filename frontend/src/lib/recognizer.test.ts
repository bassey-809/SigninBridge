import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { SignRecognizer } from './recognizer';
import { FEATURE_DIM, SEQ_LEN } from '../config';

/** A recogniser with a fake model that always gives the same scores, so the vocabulary logic can be tested. */
function fake(scores: number[]) {
  const r = new SignRecognizer();
  r.meta = { version: 1, language: 'ASL', labels: ['HELLO', 'SHOE', 'YES', 'DOG'], seqLen: SEQ_LEN, featureDim: FEATURE_DIM, core: ['HELLO', 'YES'] };
  (r as unknown as { model: unknown }).model = { predict: (t: tf.Tensor) => tf.tensor2d(Array.from({ length: t.shape[0] }, () => scores)) };
  return r;
}
const seq = Array.from({ length: SEQ_LEN }, () => new Array<number>(FEATURE_DIM).fill(0));

describe('sign vocabulary', () => {
  it('answers from every sign by default', () => {
    const r = fake([0.1, 0.5, 0.3, 0.1]);
    expect(r.predict(seq)[0].gloss).toBe('SHOE');
    expect(r.activeLabels).toHaveLength(4);
  });

  it('in core mode only answers with core signs and rescales their confidence', () => {
    const r = fake([0.1, 0.5, 0.3, 0.1]);
    r.setVocabulary(r.meta!.core!);
    const top = r.predict(seq);
    expect(top[0].gloss).toBe('YES');
    expect(top[0].confidence).toBeCloseTo(0.75, 6);
    expect(top[1]).toMatchObject({ gloss: 'HELLO' });
    expect(r.predictBatch([seq])[0]).toEqual([expect.closeTo(0.25, 6), 0, expect.closeTo(0.75, 6), 0]);
    expect(r.activeLabels).toEqual(['HELLO', 'YES']);
  });

  it('goes back to all signs, and ignores a list with no known sign', () => {
    const r = fake([0.1, 0.5, 0.3, 0.1]);
    r.setVocabulary(['YES']);
    r.setVocabulary(null);
    expect(r.predict(seq)[0].gloss).toBe('SHOE');
    r.setVocabulary(['NOPE']);
    expect(r.activeLabels).toHaveLength(4);
  });
});
