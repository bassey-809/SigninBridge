/**
 * Recognised signs (ASL gloss, in signing order) -> an English sentence.
 *
 * ASL grammar differs from English: question words often come last (PAIN WHERE = "Where is the pain?"),
 * and small words ("is", "the", "I am") are not signed. Two ways to bridge that:
 *   - ruleSentence: offline rules for the app's hospital/bank vocabulary. Free, instant, private.
 *   - AI (backend POST /api/sentence, Claude): handles any combination. Only gloss words are sent.
 * buildSentence tries the AI when enabled and falls back to the rules whenever it is unavailable.
 */
import { api } from './api';
import { glossToText } from '../config';

export type SentenceSource = 'ai' | 'rules';
export interface Sentence { text: string; source: SentenceSource }

/** Signs that are complete sentences by themselves. */
const STANDALONE: Record<string, string> = {
  HELLO: 'Hello.', GOODBYE: 'Goodbye.', YES: 'Yes.', NO: 'No.', SORRY: 'Sorry.', 'THANK-YOU': 'Thank you.',
};
/** Nouns after "I need ..." when signed alone; value = article ('' for mass nouns). */
const NEEDED: Record<string, string> = { DOCTOR: 'a', NURSE: 'a', WATER: '', MEDICINE: '', HELP: '' };
const AN = /^[aeiou]/;

const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** Join FS- letters into words: FS-A FS-N FS-N -> one token "FS:Ann". */
function joinFingerspelling(glosses: string[]): string[] {
  const out: string[] = [];
  for (const g of glosses) {
    const letter = g.startsWith('FS-') ? g.slice(3) : null;
    const last = out[out.length - 1];
    if (letter && last?.startsWith('FS:')) out[out.length - 1] = last + letter.toLowerCase();
    else out.push(letter ? 'FS:' + letter.toUpperCase() : g);
  }
  return out;
}
const isName = (t: string) => t.startsWith('FS:');
const word = (t: string) => (isName(t) ? t.slice(3) : glossToText(t));

/** One clause (no standalone signs inside) -> one sentence. */
function clause(tokens: string[]): string[] {
  const has = (g: string) => tokens.includes(g);
  const please = has('PLEASE'), today = has('TODAY');
  const neg = has('NO');
  const out: string[] = [];
  let rest = tokens.filter((t) => !['PLEASE', 'TODAY', 'NO'].includes(t));

  // SICK is a statement about the signer; say it on its own, then go on with the rest.
  if (rest.includes('SICK')) {
    out.push(`I am sick${today ? ' today' : ''}.`);
    rest = rest.filter((t) => t !== 'SICK');
    if (!rest.length) return finish(out, please);
  }
  const q = rest.includes('WHERE') ? 'WHERE' : rest.includes('WHAT') ? 'WHAT' : null;
  const nouns = rest.filter((t) => !['WHERE', 'WHAT', 'NAME', 'UNDERSTAND', 'HELP', 'WAIT', 'EMERGENCY'].includes(t));
  const phrase = nouns.map(word).join(' ');
  const names = nouns.filter(isName).map(word).map(cap);
  const when = today && !out.length ? ' today' : '';

  let s: string;
  if (rest.includes('NAME')) {
    s = q === 'WHAT' || !names.length ? 'What is your name?' : `My name is ${names.join(' ')}.`;
  } else if (rest.includes('UNDERSTAND')) {
    s = neg ? "I don't understand." : q ? 'Do you understand?' : 'I understand.';
  } else if (q === 'WHERE') {
    s = !phrase ? 'Where?' : names.length === nouns.length ? `Where is ${names.join(' ')}?` : `Where is the ${phrase}?`;
  } else if (q === 'WHAT') {
    s = phrase ? `What ${phrase}?` : 'What?';
  } else if (rest.includes('EMERGENCY')) {
    s = 'This is an emergency.';
  } else if (rest.includes('HELP')) {
    s = `I need help${phrase ? ` with the ${phrase}` : ''}${when}.`;
  } else if (rest.includes('WAIT')) {
    s = 'Please wait.';
  } else if (nouns.length === 1 && nouns[0] === 'PAIN') {
    s = `I am in pain${when}.`;
  } else if (nouns.length === 1 && nouns[0] in NEEDED) {
    const art = NEEDED[nouns[0]];
    s = `I need ${art ? (AN.test(phrase) ? 'an ' : art + ' ') : ''}${phrase}${when}.`;
  } else if (phrase) {
    s = cap(phrase) + when + '.';
  } else {
    s = neg ? 'No.' : '';
  }
  if (s) out.push(s);
  return finish(out, please);
}

function finish(out: string[], please: boolean): string[] {
  if (please && out.length && !/^please\b/i.test(out[out.length - 1])) {
    out[out.length - 1] = out[out.length - 1].replace(/([.?])$/, ', please$1');
  } else if (please && !out.length) {
    out.push('Please.');
  }
  return out;
}

/** Offline rules: gloss words (signing order) -> English. Always returns something for a non-empty input. */
export function ruleSentence(glosses: string[]): string {
  const tokens = joinFingerspelling(glosses);
  const sentences: string[] = [];
  let current: string[] = [];
  const flush = () => { if (current.length) sentences.push(...clause(current)); current = []; };
  tokens.forEach((t, i) => {
    // NO next to UNDERSTAND is a negation, not a stand-alone "No."
    const negation = t === 'NO' && (tokens[i + 1] === 'UNDERSTAND' || tokens[i - 1] === 'UNDERSTAND');
    if (t in STANDALONE && !negation) { flush(); sentences.push(STANDALONE[t]); }
    else current.push(t);
  });
  flush();
  return sentences.join(' ');
}

/** AI first (if enabled and the server has it), offline rules otherwise. Never throws. */
export async function buildSentence(glosses: string[], useAi: boolean): Promise<Sentence> {
  if (useAi && glosses.length > 1) {
    try {
      const r = await api.sentence(glosses);
      if (r.text) return { text: r.text, source: 'ai' };
    } catch { /* not configured, offline or failed: fall back to the rules */ }
  }
  return { text: ruleSentence(glosses), source: 'rules' };
}
