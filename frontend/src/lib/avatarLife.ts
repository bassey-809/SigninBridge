/**
 * What makes the 3D avatar look alive between and during signs: facial grammar, blinking, breathing
 * and small eye movements. Pure functions, so they can be tested without WebGL.
 *
 * Facial grammar (ASL): the face is part of the language.
 *  - WH-questions (WHERE, WHAT, WHO, WHY, HOW, WHEN, WHICH): eyebrows drawn down, held for the whole question.
 *  - Yes/no questions ("Do you understand?"): eyebrows raised, held for the whole question.
 *  - Some signs carry their own expression (PAIN, SORRY: concerned; HELLO, THANK-YOU: friendly).
 * These are the basic, well-documented rules; a Deaf signer should review them.
 *
 * Weights use the ARKit blend-shape names, which the avatar model (MakeHuman/MPFB) provides.
 */
export type Weights = Record<string, number>;
export type SentenceType = 'wh' | 'yn' | null;

export const WH_SIGNS = new Set(['WHERE', 'WHAT', 'WHO', 'WHY', 'HOW', 'WHEN', 'WHICH']);

const both = (base: string, v: number): Weights => ({ [`${base}Left`]: v, [`${base}Right`]: v });

/** A question's type from the English text and its signs (null for a statement). */
export function sentenceType(text: string, glosses: string[]): SentenceType {
  if (!text.trim().endsWith('?')) return null;
  return glosses.some((g) => WH_SIGNS.has(g)) ? 'wh' : 'yn';
}

const SIGN_FACES: Record<string, Weights> = {
  PAIN: { browInnerUp: 0.85, ...both('mouthFrown', 0.45), ...both('eyeSquint', 0.4) },
  SICK: { browInnerUp: 0.75, ...both('mouthFrown', 0.4), ...both('eyeSquint', 0.3) },
  SORRY: { browInnerUp: 0.85, ...both('mouthFrown', 0.35) },
  HELP: { browInnerUp: 0.5 },
  HELLO: { ...both('mouthSmile', 0.7), ...both('cheekSquint', 0.35) },
  'THANK-YOU': { ...both('mouthSmile', 0.75), ...both('cheekSquint', 0.4) },
  GOODBYE: { ...both('mouthSmile', 0.65), ...both('cheekSquint', 0.3) },
  PLEASE: { ...both('mouthSmile', 0.4), browInnerUp: 0.3 },
  YES: { ...both('mouthSmile', 0.35) },
  NO: { ...both('browDown', 0.45), ...both('mouthPress', 0.35) },
};

/** Resting face: relaxed, with a hint of a smile (a friendly interpreter). */
export const NEUTRAL: Weights = both('mouthSmile', 0.15);

/** Target facial weights for the sign being performed (null = not signing) within a sentence of the given type. */
export function expressionFor(gloss: string | null, type: SentenceType): Weights {
  const out: Weights = { ...(gloss ? SIGN_FACES[gloss] ?? {} : NEUTRAL) };
  if (gloss && type === 'wh') {
    Object.assign(out, both('browDown', 1), both('eyeSquint', Math.max(out.eyeSquintLeft ?? 0, 0.4)));
    delete out.browInnerUp;
  } else if (gloss && type === 'yn') {
    Object.assign(out, { browInnerUp: 1 }, both('browOuterUp', 0.9), both('eyeWide', 0.4));
    delete out.browDownLeft; delete out.browDownRight;
  }
  return out;
}

/** Eyelid closure (0..1) for a blink that started `sinceStart` seconds ago: fast close, slower open. */
export function blinkAmount(sinceStart: number): number {
  const CLOSE = 0.07, OPEN = 0.13;
  if (sinceStart < 0 || sinceStart > CLOSE + OPEN) return 0;
  return sinceStart < CLOSE ? sinceStart / CLOSE : 1 - (sinceStart - CLOSE) / OPEN;
}

/** Seconds until the next blink: people blink every 2-6 s, so a fixed rhythm would look mechanical. */
export const nextBlinkDelay = (rand: () => number = Math.random): number => 2 + rand() * 4;

/** Small chest rotation (radians) for breathing, about 15 breaths a minute. */
export const breathAngle = (t: number): number => 0.012 * Math.sin((2 * Math.PI * t) / 4);

/** Slow, small head sway (radians, around the vertical and sideways axes) while idle. */
export function idleSway(t: number): { yaw: number; pitch: number; roll: number } {
  return {
    yaw: 0.035 * Math.sin(t * 0.37) + 0.015 * Math.sin(t * 0.91),
    pitch: 0.015 * Math.sin(t * 0.53 + 1),
    roll: 0.012 * Math.sin(t * 0.29 + 2),
  };
}

/** A small glance (eye blend shapes) to a random nearby point; x > 0 looks to the avatar's left. */
export function glance(x: number, y: number): Weights {
  const h = Math.min(1, Math.abs(x)), v = Math.min(1, Math.abs(y));
  const w: Weights = {};
  if (x > 0) { w.eyeLookOutLeft = h; w.eyeLookInRight = h; } else if (x < 0) { w.eyeLookInLeft = h; w.eyeLookOutRight = h; }
  if (y > 0) { w.eyeLookUpLeft = v; w.eyeLookUpRight = v; } else if (y < 0) { w.eyeLookDownLeft = v; w.eyeLookDownRight = v; }
  return w;
}

/** Move each weight towards its target (missing targets go to 0) with time constant `tau` seconds. */
export function easeWeights(current: Weights, target: Weights, dt: number, tau: number): Weights {
  const k = 1 - Math.exp(-dt / tau);
  const out: Weights = {};
  for (const key of new Set([...Object.keys(current), ...Object.keys(target)])) {
    const v = (current[key] ?? 0) + ((target[key] ?? 0) - (current[key] ?? 0)) * k;
    if (Math.abs(v) > 1e-4 || (target[key] ?? 0) !== 0) out[key] = v;
  }
  return out;
}
