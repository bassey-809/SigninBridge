/**
 * English -> sign-language gloss.
 *
 * Version 1 is RULE-BASED so it is predictable and explainable:
 *   1. If the sentence exactly matches a phrase-pack phrase, use that phrase's hand-written gloss.
 *   2. Otherwise: lowercase -> drop filler words -> map words to gloss -> apply word-order rules.
 *      Words we do not know (e.g. names) are flagged known:false so the avatar fingerspells them.
 *
 * With the "Use AI" setting on, translateStaff() asks the server's AI (Gemini or Claude) instead, giving it
 * the list of signs the app has, and falls back to these rules if the AI is unavailable.
 *
 * LIMITATION: these rules are a simplification written for a prototype; ASL/other sign languages
 * have their own grammar (facial grammar, spatial agreement...). Have a fluent signer review the output.
 */
import { STARTER_VOCAB } from '../config';
import { api } from './api';
import type { GlossToken, Phrase, PlayItem } from '../types';

export interface GlossTranslator {
  translate(text: string, phrases?: Phrase[]): Promise<GlossToken[]>;
}

const CONTRACTIONS: Record<string, string[]> = {
  "don't": ['not'], "doesn't": ['not'], "didn't": ['not'], "won't": ['not'], "can't": ['cannot'],
  "i'm": ['i'], "i'll": ['i'], "i've": ['i'], "you're": ['you'], "you'll": ['you'], "you've": ['you'],
  "it's": [], "that's": [], "what's": ['what'], "where's": ['where'], "who's": ['who'], "how's": ['how'], "let's": ['we'],
};

/** Words that carry no sign of their own. */
const DROP = new Set([
  'a', 'an', 'the', 'is', 'are', 'am', 'be', 'been', 'being', 'was', 'were', 'do', 'does', 'did', 'to', 'of',
  'this', 'that', 'these', 'those', 'please', 'will', 'would', 'can', 'could', 'shall', 'should', 'may', 'might',
  'just', 'so', 'it', 'its', 'for', 'at', 'on', 'in', 'with', 'and', 'or', 'there', 'here\'s', 'some', 'any',
]);

const WORDS: Record<string, string> = {
  i: 'ME', me: 'ME', my: 'MY', mine: 'MY', you: 'YOU', your: 'YOUR', yours: 'YOUR', we: 'WE', us: 'WE', he: 'HE-SHE-IT', she: 'HE-SHE-IT', him: 'HE-SHE-IT', her: 'HE-SHE-IT', they: 'THEY',
  take: 'TAKE', takes: 'TAKE', took: 'TAKE', taking: 'TAKE', give: 'GIVE', show: 'SHOW', bring: 'BRING',
  medicine: 'MEDICINE', medication: 'MEDICINE', pill: 'MEDICINE', pills: 'MEDICINE', tablet: 'MEDICINE', tablets: 'MEDICINE',
  doctor: 'DOCTOR', dr: 'DOCTOR', nurse: 'NURSE', hospital: 'HOSPITAL', clinic: 'HOSPITAL',
  pain: 'PAIN', hurt: 'PAIN', hurts: 'PAIN', ache: 'PAIN', sick: 'SICK', ill: 'SICK', emergency: 'EMERGENCY',
  allergy: 'ALLERGY', allergies: 'ALLERGY', allergic: 'ALLERGY',
  where: 'WHERE', what: 'WHAT', when: 'WHEN', who: 'WHO', why: 'WHY', how: 'HOW',
  money: 'MONEY', cash: 'MONEY', bank: 'BANK', account: 'ACCOUNT', open: 'OPEN', withdraw: 'TAKE-OUT', deposit: 'PUT-IN',
  want: 'WANT', wants: 'WANT', need: 'NEED', needs: 'NEED', help: 'HELP', have: 'HAVE', has: 'HAVE', had: 'HAVE',
  sign: 'SIGN', signature: 'SIGN', wait: 'WAIT', understand: 'UNDERSTAND', name: 'NAME', water: 'WATER',
  see: 'SEE', call: 'CALL-PHONE', phone: 'CALL-PHONE', must: 'HAVE-TO', repeat: 'AGAIN', again: 'AGAIN', not: 'NOT', cannot: 'CANNOT',
  yes: 'YES', yeah: 'YES', no: 'NO', hello: 'HELLO', hi: 'HELLO', goodbye: 'GOODBYE', bye: 'GOODBYE',
  thanks: 'THANK-YOU', sorry: 'SORRY', today: 'TODAY', tomorrow: 'TOMORROW', yesterday: 'YESTERDAY', now: 'NOW',
  day: 'DAY', days: 'DAY', week: 'WEEK', night: 'NIGHT', morning: 'MORNING', twice: 'TWO-TIMES', once: 'ONE-TIME',
  id: 'ID', here: 'HERE', form: 'FORM',
  // Everyday words of the Google ASL Signs vocabulary whose sign has another name.
  mum: 'MOM', mommy: 'MOM', mother: 'MOM', daddy: 'DAD', father: 'DAD', grandmother: 'GRANDMA', grandfather: 'GRANDPA',
  kid: 'CHILD', kids: 'CHILD', children: 'CHILD', foot: 'FEET', teeth: 'TOOTH', tired: 'SLEEPY', angry: 'MAD',
  shop: 'STORE', cop: 'POLICE', firefighter: 'FIREMAN', television: 'TV', tv: 'TV', toilet: 'POTTY', bathroom: 'POTTY',
  zero: 'ZERO', one: 'ONE', two: 'TWO', three: 'THREE', four: 'FOUR', five: 'FIVE', six: 'SIX', seven: 'SEVEN', eight: 'EIGHT', nine: 'NINE', ten: 'TEN',
  '0': 'ZERO', '1': 'ONE', '2': 'TWO', '3': 'THREE', '4': 'FOUR', '5': 'FIVE', '6': 'SIX', '7': 'SEVEN', '8': 'EIGHT', '9': 'NINE', '10': 'TEN',
};

const BIGRAMS: Record<string, string> = { 'thank you': 'THANK-YOU', 'have to': 'HAVE-TO', 'ice cream': 'ICE-CREAM', 'french fries': 'FRENCH-FRIES' };

const LEXICON = new Set<string>([...Object.values(WORDS), ...STARTER_VOCAB.map((v) => v.gloss)]);
const TIME_WORDS = new Set(['TODAY', 'TOMORROW', 'YESTERDAY', 'NOW']);
const WH_WORDS = new Set(['WHERE', 'WHAT', 'WHEN', 'WHO', 'WHY', 'HOW']);
const OBJECT_FIRST_VERBS = new Set(['TAKE', 'SHOW', 'BRING', 'GIVE']);
const NOT_AN_OBJECT = new Set(['HERE', 'NOW', 'YOU', 'ME', 'TODAY', 'TOMORROW', 'YESTERDAY']);
const NUMBERS = new Set(['ZERO', 'ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE', 'TEN']);
const FREQUENCY = new Set(['TWO-TIMES', 'ONE-TIME']);
const PERIOD = new Set(['DAY', 'WEEK']);

export function normalise(text: string): string {
  return text
    .toLowerCase()
    .replace(/[’‘]/g, "'")
    .replace(/[^a-z0-9'\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/** The sentence -> gloss algorithm. Pure and synchronous (easy to unit-test). */
export function translateToGloss(text: string, phrases: Phrase[] = []): GlossToken[] {
  const norm = normalise(text);
  if (!norm) return [];

  const extraLexicon = new Set<string>();
  for (const p of phrases) p.gloss.split(/\s+/).forEach((g) => extraLexicon.add(g));
  const isKnown = (g: string) => LEXICON.has(g) || extraLexicon.has(g);

  // 1. exact phrase-pack match -> use the curated gloss
  const hit = phrases.find((p) => normalise(p.text) === norm);
  if (hit) return hit.gloss.split(/\s+/).filter(Boolean).map((g) => ({ gloss: g, known: true }));

  // 2. word-level rules
  const raw = norm.split(' ').flatMap((w) => CONTRACTIONS[w] ?? [w]);
  let tokens: GlossToken[] = [];
  for (let i = 0; i < raw.length; i++) {
    const pair = `${raw[i]} ${raw[i + 1] ?? ''}`;
    if (BIGRAMS[pair]) { tokens.push({ gloss: BIGRAMS[pair], known: true }); i++; continue; }
    const w = raw[i];
    if (DROP.has(w)) continue;
    const mapped = WORDS[w];
    if (mapped) { tokens.push({ gloss: mapped, known: true }); continue; }
    const g = w.toUpperCase().replace(/[^A-Z0-9-]/g, '');
    if (g) tokens.push({ gloss: g, known: isKnown(g) });
  }

  // 3. time words go first
  tokens = [...tokens.filter((t) => TIME_WORDS.has(t.gloss)), ...tokens.filter((t) => !TIME_WORDS.has(t.gloss))];

  // 4. "TWO-TIMES DAY" -> "DAY TWO-TIMES"
  for (let i = 0; i < tokens.length - 1; i++) {
    if (FREQUENCY.has(tokens[i].gloss) && PERIOD.has(tokens[i + 1].gloss)) {
      [tokens[i], tokens[i + 1]] = [tokens[i + 1], tokens[i]];
      i++;
    }
  }

  // 5. question words go last
  tokens = [...tokens.filter((t) => !WH_WORDS.has(t.gloss)), ...tokens.filter((t) => WH_WORDS.has(t.gloss))];

  // 6. commands: "TAKE MEDICINE ..." -> "MEDICINE TAKE ..." (object before verb)
  if (tokens.length >= 2 && OBJECT_FIRST_VERBS.has(tokens[0].gloss) && !NOT_AN_OBJECT.has(tokens[1].gloss) && !WH_WORDS.has(tokens[1].gloss)) {
    let end = 1; // the object may start with a number: "take two pills" -> TWO MEDICINE TAKE
    while (end < tokens.length - 1 && NUMBERS.has(tokens[end].gloss)) end++;
    tokens = [...tokens.slice(1, end + 1), tokens[0], ...tokens.slice(end + 1)];
  }

  // 7. remove immediate repeats
  return tokens.filter((t, i) => i === 0 || t.gloss !== tokens[i - 1].gloss);
}

export class RuleBasedGlossTranslator implements GlossTranslator {
  async translate(text: string, phrases: Phrase[] = []): Promise<GlossToken[]> {
    return translateToGloss(text, phrases);
  }
}

export interface StaffTranslation { tokens: GlossToken[]; source: 'rules' | 'ai' }

/**
 * Staff English -> gloss for the avatar.
 *  1. A sentence that exactly matches a phrase-pack phrase uses its reviewed gloss (never the AI).
 *  2. With AI on, the server's AI translates into ASL order using ONLY the app's signs: those with
 *     recorded motion first, then other known signs (word cards). Any other word comes back as
 *     fingerspelling, so the avatar never performs an invented sign.
 *  3. If the AI is off, unavailable or fails, the built-in rules are used.
 * The staff member's sentence is sent to the server's AI provider (see Settings → AI).
 */
export async function translateStaff(text: string, phrases: Phrase[], library: Record<string, number[][]>, useAi: boolean,
  rules: GlossTranslator = new RuleBasedGlossTranslator()): Promise<StaffTranslation> {
  const curated = phrases.some((p) => normalise(p.text) === normalise(text));
  if (useAi && !curated) {
    const motion = Object.keys(library).filter((g) => !g.startsWith('FS-'));
    const known = new Set<string>(LEXICON);
    for (const p of phrases) p.gloss.split(/\s+/).forEach((x) => x && known.add(x));
    const card = [...known].filter((x) => !library[x] && !x.startsWith('FS-'));
    try {
      const r = await api.gloss(text, motion, card);
      if (r.tokens.length > 0) return { tokens: r.tokens, source: 'ai' };
    } catch { /* not configured, offline or failed: fall back to the rules */ }
  }
  return { tokens: await rules.translate(text, phrases), source: 'rules' };
}

/** "EYES" -> "EYE", "JUMPING" -> "JUMP", "DANCED" -> "DANCE" when only the plain form is a known sign. */
export function stemInLibrary(gloss: string, library: Record<string, number[][]>): string | null {
  const tries = [gloss.replace(/IES$/, 'Y'), gloss.replace(/ES$/, ''), gloss.replace(/S$/, ''), gloss.replace(/ING$/, ''),
    gloss.replace(/ING$/, 'E'), gloss.replace(/(.)\1ING$/, '$1'), gloss.replace(/ED$/, ''), gloss.replace(/D$/, ''), gloss.replace(/(.)\1ED$/, '$1')];
  return tries.find((g) => g !== gloss && g.length >= 2 && library[g]) ?? null;
}

/**
 * Gloss tokens -> avatar steps. A sign with a recorded motion plays it; a known sign without
 * motion shows a caption card; an unknown word (e.g. a name) is fingerspelled letter by letter.
 */
export function planSigns(tokens: GlossToken[], library: Record<string, number[][]>): PlayItem[] {
  const items: PlayItem[] = [];
  // An empty frame list is a built-in sign that has not been downloaded (see withFrames): show its card.
  const motion = (g: string) => (library[g]?.length ? library[g] : null);
  for (const raw of tokens) {
    const t = library[raw.gloss] || raw.known ? raw : { ...raw, gloss: stemInLibrary(raw.gloss, library) ?? raw.gloss };
    const frames = motion(t.gloss);
    if (frames || library[t.gloss] || t.known) {
      items.push({ kind: 'sign', gloss: t.gloss, caption: t.gloss, frames });
    } else {
      for (const ch of t.gloss) {
        if (/[A-Z0-9]/.test(ch)) items.push({ kind: 'letter', gloss: `FS-${ch}`, caption: ch, frames: motion(`FS-${ch}`) });
      }
    }
  }
  return items;
}
