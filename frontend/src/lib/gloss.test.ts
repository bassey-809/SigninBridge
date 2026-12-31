import { describe, expect, it } from 'vitest';
import { DEFAULT_PACKS } from './defaultPacks';
import { planSigns, translateToGloss } from './gloss';

const g = (text: string, phrases = DEFAULT_PACKS.flatMap((p) => p.phrases)) => translateToGloss(text, phrases).map((t) => t.gloss);
const rules = (text: string) => translateToGloss(text, []).map((t) => t.gloss); // rules only, no phrase table

describe('rule-based gloss', () => {
  it('translates the example from the brief', () => {
    expect(rules('Please take this medicine twice a day')).toEqual(['MEDICINE', 'TAKE', 'DAY', 'TWO-TIMES']);
  });

  it('puts question words last and drops filler', () => {
    expect(rules('Where is the pain?')).toEqual(['PAIN', 'WHERE']);
    expect(rules('What is your name?')).toEqual(['YOUR', 'NAME', 'WHAT']);
  });

  it('puts time words first', () => {
    expect(rules('The doctor will see you now')).toEqual(['NOW', 'DOCTOR', 'SEE', 'YOU']);
    expect(rules('I need medicine tomorrow')).toEqual(['TOMORROW', 'ME', 'NEED', 'MEDICINE']);
  });

  it('handles thank you, contractions and numbers', () => {
    expect(rules('Thank you!')).toEqual(['THANK-YOU']);
    expect(rules("I don't understand")).toEqual(['ME', 'NOT', 'UNDERSTAND']);
    expect(rules('take 2 pills')).toEqual(['TWO', 'MEDICINE', 'TAKE']);
  });

  it('does not reorder when the verb is followed by HERE', () => {
    expect(rules('sign here')).toEqual(['SIGN', 'HERE']);
  });

  it('flags unknown words (names) as not known', () => {
    const t = translateToGloss('My name is Kwame', []);
    expect(t.map((x) => x.gloss)).toEqual(['MY', 'NAME', 'KWAME']);
    expect(t.map((x) => x.known)).toEqual([true, true, false]);
  });

  it('returns nothing for empty input', () => {
    expect(rules('   ')).toEqual([]);
    expect(rules('?!')).toEqual([]);
  });
});

describe('phrase-pack lookup', () => {
  it('uses the curated gloss on an exact (punctuation/case-insensitive) match', () => {
    expect(g('where is the pain')).toEqual(['PAIN', 'WHERE']);
    expect(g('PLEASE SIGN HERE!')).toEqual(['PLEASE', 'SIGN', 'HERE']);
    expect(g('Do you have allergies?')).toEqual(['YOU', 'ALLERGY', 'HAVE']);
  });
});

describe('planSigns', () => {
  it('plays recorded motion, cards for known signs and fingerspells unknown words', () => {
    const library = { PAIN: [[1]], 'FS-K': [[2]] };
    const items = planSigns(translateToGloss('pain doctor Kwa', []), library);
    expect(items.map((i) => [i.kind, i.gloss, i.frames !== null])).toEqual([
      ['sign', 'PAIN', true],
      ['sign', 'DOCTOR', false],
      ['letter', 'FS-K', true],
      ['letter', 'FS-W', false],
      ['letter', 'FS-A', false],
    ]);
  });
});

describe('stemInLibrary', () => {
  it('finds the plain form of a plural or verb when only that is a sign', async () => {
    const { stemInLibrary } = await import('./gloss');
    const lib = { EYE: [], JUMP: [], DANCE: [], CRY: [], STOP: [] };
    expect(stemInLibrary('EYES', lib)).toBe('EYE');
    expect(stemInLibrary('JUMPING', lib)).toBe('JUMP');
    expect(stemInLibrary('DANCED', lib)).toBe('DANCE');
    expect(stemInLibrary('DANCING', lib)).toBe('DANCE');
    expect(stemInLibrary('CRIES', lib)).toBe('CRY');
    expect(stemInLibrary('STOPPED', lib)).toBe('STOP');
    expect(stemInLibrary('HOUSE', lib)).toBeNull();
  });
});
