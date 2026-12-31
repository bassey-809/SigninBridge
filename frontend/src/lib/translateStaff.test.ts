import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from './api';
import { translateStaff } from './gloss';
import type { Phrase } from '../types';

const library = { PAIN: [[0]], WHERE: [[0]], 'FS-A': [[0]] };
const phrases: Phrase[] = [{ id: 'p1', text: 'Where is the pain?', gloss: 'PAIN WHERE' } as Phrase];

afterEach(() => vi.restoreAllMocks());

describe('translateStaff', () => {
  it('uses the AI with the sign lists when AI is on', async () => {
    const spy = vi.spyOn(api, 'gloss').mockResolvedValue({ tokens: [{ gloss: 'PAIN', known: true }, { gloss: 'WHERE', known: true }], source: 'ai' });
    const r = await translateStaff('Where does it hurt?', phrases, library, true);
    expect(r).toEqual({ tokens: [{ gloss: 'PAIN', known: true }, { gloss: 'WHERE', known: true }], source: 'ai' });
    const [text, motion, card] = spy.mock.calls[0];
    expect(text).toBe('Where does it hurt?');
    expect(motion).toEqual(['PAIN', 'WHERE']);                 // recorded signs, not fingerspelling letters
    expect(card).toContain('DOCTOR');                          // other known signs
    expect(card).not.toContain('PAIN');                        // not listed twice
  });

  it('keeps a reviewed phrase-pack gloss and never asks the AI for it', async () => {
    const spy = vi.spyOn(api, 'gloss');
    const r = await translateStaff('where is the pain', phrases, library, true);
    expect(spy).not.toHaveBeenCalled();
    expect(r.source).toBe('rules');
    expect(r.tokens.map((t) => t.gloss)).toEqual(['PAIN', 'WHERE']);
  });

  it('falls back to the rules when the AI fails or is off', async () => {
    vi.spyOn(api, 'gloss').mockRejectedValue(new Error('503'));
    const failed = await translateStaff('Take the medicine', phrases, library, true);
    expect(failed.source).toBe('rules');
    expect(failed.tokens.map((t) => t.gloss)).toEqual(['MEDICINE', 'TAKE']);
    const spy = vi.spyOn(api, 'gloss');
    spy.mockClear();
    expect((await translateStaff('Take the medicine', phrases, library, false)).source).toBe('rules');
    expect(spy).not.toHaveBeenCalled();
  });
});

describe('planSigns with built-in signs not downloaded yet', () => {
  it('shows a card for a sign whose motion is not loaded, and plays it once loaded', async () => {
    const { planSigns } = await import('./gloss');
    const tokens = [{ gloss: 'HOW', known: false }];
    expect(planSigns(tokens, { HOW: [] })).toEqual([{ kind: 'sign', gloss: 'HOW', caption: 'HOW', frames: null }]);
    const frames = [[1, 2, 3]];
    expect(planSigns(tokens, { HOW: frames })[0].frames).toBe(frames);
  });
});

describe('withFrames', () => {
  afterEach(() => vi.unstubAllGlobals());
  it('downloads only the built-in signs that are needed and not loaded yet', async () => {
    const { withFrames } = await import('./api');
    const fetchMock = vi.fn(async (url: string) => ({ ok: true, json: async () => ({ frames: [[url.includes('HOW') ? 7 : 0]] }) }));
    vi.stubGlobal('fetch', fetchMock);
    const lib = { HOW: [] as number[][], YES: [[1]], NO: [] as number[][] };
    const out = await withFrames(lib, ['HOW', 'YES', 'HOW', 'OTHER']);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(out.HOW).toEqual([[7]]);
    expect(out.YES).toEqual([[1]]);
    expect(out.NO).toEqual([]);           // not needed: left for later
    expect(lib.HOW).toEqual([]);          // the original is not changed
  });
});
