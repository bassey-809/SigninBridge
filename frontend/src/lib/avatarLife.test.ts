import { describe, expect, it } from 'vitest';
import { blinkAmount, easeWeights, expressionFor, glance, nextBlinkDelay, sentenceType } from './avatarLife';

describe('avatar facial grammar', () => {
  it('classifies questions', () => {
    expect(sentenceType('Where is the pain?', ['PAIN', 'WHERE'])).toBe('wh');
    expect(sentenceType('Do you understand?', ['YOU', 'UNDERSTAND'])).toBe('yn');
    expect(sentenceType('Please wait here', ['PLEASE', 'WAIT', 'HERE'])).toBeNull();
  });

  it('holds lowered brows across a WH-question and raised brows across a yes/no question', () => {
    const wh = expressionFor('PAIN', 'wh');
    expect(wh.browDownLeft).toBeGreaterThan(0.5);
    expect(wh.browInnerUp).toBeUndefined();          // the question's brows win over the sign's
    expect(wh.mouthFrownLeft).toBeGreaterThan(0);    // the sign's mouth stays
    const yn = expressionFor('UNDERSTAND', 'yn');
    expect(yn.browOuterUpLeft).toBeGreaterThan(0.5);
    expect(yn.browDownLeft).toBeUndefined();
  });

  it('gives some signs their own expression and a relaxed face when idle', () => {
    expect(expressionFor('HELLO', null).mouthSmileLeft).toBeGreaterThan(0.3);
    expect(expressionFor('SORRY', null).browInnerUp).toBeGreaterThan(0.3);
    expect(expressionFor(null, 'wh')).toEqual({ mouthSmileLeft: 0.15, mouthSmileRight: 0.15 });
  });
});

describe('avatar life', () => {
  it('blinks quickly and fully', () => {
    expect(blinkAmount(-0.1)).toBe(0);
    expect(blinkAmount(0.07)).toBeCloseTo(1);
    expect(blinkAmount(0.3)).toBe(0);
    expect(nextBlinkDelay(() => 0)).toBe(2);
    expect(nextBlinkDelay(() => 1)).toBe(6);
  });

  it('moves both eyes the same way for a glance', () => {
    expect(glance(0.2, 0)).toEqual({ eyeLookOutLeft: 0.2, eyeLookInRight: 0.2 });
    expect(glance(-0.2, -0.1)).toEqual({ eyeLookInLeft: 0.2, eyeLookOutRight: 0.2, eyeLookDownLeft: 0.1, eyeLookDownRight: 0.1 });
  });

  it('eases weights towards the target and drops ones that reach zero', () => {
    let w = easeWeights({ browDownLeft: 1 }, { mouthSmileLeft: 0.5 }, 10, 0.1);
    expect(w).toEqual({ mouthSmileLeft: 0.5 });
    w = easeWeights({}, { mouthSmileLeft: 1 }, 0.1, 0.1);
    expect(w.mouthSmileLeft).toBeCloseTo(1 - Math.exp(-1));
  });
});
