/**
 * Central configuration.
 * SEQ_LEN, FEATURE_DIM and the landmark index lists MUST match training/config.py and backend/app/config.py.
 * If you change them, existing recordings and trained models become invalid.
 */

export const LANGUAGE = 'ASL'; // Version 1 target sign language (change the vocabulary below + record your own data to switch)

// ---- Features ---------------------------------------------------------------------------------
export const SEQ_LEN = 30;
/** Pose landmarks used: nose, L/R shoulder, L/R elbow, L/R wrist (MediaPipe pose indices). */
export const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];
/** Face landmarks used: nose tip, inner lips (top/bottom), mouth corners, eye corners, eyebrows. */
export const FACE_IDX = [1, 13, 14, 61, 291, 33, 263, 70, 300, 105, 334];
export const HAND_POINTS = 21;
export const FEATURE_DIM = (POSE_IDX.length + 2 * HAND_POINTS + FACE_IDX.length) * 3; // = 180
/** Start offset and length of each block inside a feature vector. */
export const BLOCKS = {
  pose: { start: 0, len: POSE_IDX.length * 3 },
  left: { start: POSE_IDX.length * 3, len: HAND_POINTS * 3 },
  right: { start: POSE_IDX.length * 3 + HAND_POINTS * 3, len: HAND_POINTS * 3 },
  face: { start: POSE_IDX.length * 3 + 2 * HAND_POINTS * 3, len: FACE_IDX.length * 3 },
} as const;

/** A wrist counts as "signing height" when it is above this many shoulder-widths below the shoulders. */
export const ACTIVE_WRIST_Y_MAX = 1.6;
/** Frames without raised hands that end a sign (~0.3 s at 30 fps). */
export const END_GAP_FRAMES = 10;
export const MAX_SIGN_FRAMES = 120;
/** Continuous signing: longest run read at once (10 s at 30 fps) before it is decoded into signs. */
export const CONTINUOUS_MAX_FRAMES = 300;
export const MIN_SIGN_FRAMES = 6;
/** Data collection: seconds to record each attempt and countdown before it. */
export const RECORD_MS = 3000;
export const COUNTDOWN_S = 2;

// ---- Services ---------------------------------------------------------------------------------
export const API_BASE: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';
export const MODEL_URL: string = import.meta.env.VITE_MODEL_URL ?? '/models/signbridge/model.json';
export const LABELS_URL: string = import.meta.env.VITE_LABELS_URL ?? '/models/signbridge/labels.json';
/**
 * Sign vocabulary. One model knows ~270 signs. "core" only allows the ~25 hospital and bank signs listed
 * in labels.json ("core"), which makes it much more accurate; "extended" allows all of them.
 * See docs/MODEL_KAGGLE_ASL.md for the measured accuracy of each.
 */
export type Vocabulary = 'core' | 'extended';

const LOCAL = import.meta.env.VITE_MEDIAPIPE_LOCAL === 'true';
const GCS = 'https://storage.googleapis.com/mediapipe-models';
export const MEDIAPIPE = {
  wasmBase: LOCAL ? '/mediapipe/wasm' : 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm',
  hand: LOCAL ? '/mediapipe/hand_landmarker.task' : `${GCS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  pose: LOCAL ? '/mediapipe/pose_landmarker_lite.task' : `${GCS}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
  face: LOCAL ? '/mediapipe/face_landmarker.task' : `${GCS}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
  faceEvery: 3, // run the (slowest) face model every N frames
};

// ---- Behaviour --------------------------------------------------------------------------------
/**
 * Signs the camera often mixes up. If the top answer is one of a pair and the other is close behind
 * (at least LOOKALIKE_MIN), the app asks before speaking even when confidence is above the threshold.
 * NURSE/DOCTOR: both tap the wrist, only the hand shape differs. A safety net on top of the fine-tuned
 * model: on the 15 held-out signers it asks in 0.4 % of signs (with the previous model it caught every
 * confident NURSE/DOCTOR swap; the current model made none there, but webcams differ from test videos).
 */
export const LOOKALIKE_PAIRS: [string, string][] = [['NURSE', 'DOCTOR']];
export const LOOKALIKE_MIN = 0.1;

export const DEFAULT_SETTINGS = { threshold: 0.75, speak: true, rate: 1, consent: false, overlay: true, continuous: true, aiSentences: false, avatar3d: true, vocabulary: 'core' as Vocabulary };
/** After the last recognised sign, wait this long before the sentence is committed and spoken. */
export const UTTERANCE_IDLE_MS = 1500;
export const SIGN_MS = 1400;     // avatar: duration of one recorded sign
export const CARD_MS = 1000;     // avatar: caption card when no motion is recorded
export const LETTER_MS = 650;    // avatar: one fingerspelled letter card

// ---- Starter vocabulary (about 25 signs) ------------------------------------------------------
export interface VocabEntry { gloss: string; text: string }
export const STARTER_VOCAB: VocabEntry[] = [
  { gloss: 'HELLO', text: 'hello' }, { gloss: 'GOODBYE', text: 'goodbye' },
  { gloss: 'YES', text: 'yes' }, { gloss: 'NO', text: 'no' },
  { gloss: 'PLEASE', text: 'please' }, { gloss: 'THANK-YOU', text: 'thank you' },
  { gloss: 'SORRY', text: 'sorry' }, { gloss: 'HELP', text: 'help' },
  { gloss: 'PAIN', text: 'pain' }, { gloss: 'DOCTOR', text: 'doctor' },
  { gloss: 'NURSE', text: 'nurse' }, { gloss: 'MEDICINE', text: 'medicine' },
  { gloss: 'HOSPITAL', text: 'hospital' }, { gloss: 'WATER', text: 'water' },
  { gloss: 'MONEY', text: 'money' }, { gloss: 'BANK', text: 'bank' },
  { gloss: 'ACCOUNT', text: 'account' }, { gloss: 'UNDERSTAND', text: 'understand' },
  { gloss: 'NAME', text: 'name' }, { gloss: 'WHERE', text: 'where' },
  { gloss: 'WHAT', text: 'what' }, { gloss: 'EMERGENCY', text: 'emergency' },
  { gloss: 'SICK', text: 'sick' }, { gloss: 'TODAY', text: 'today' },
  { gloss: 'WAIT', text: 'wait' }, { gloss: 'YOU', text: 'you' },
  { gloss: 'HOW', text: 'how' },
];

/** English for Google ASL Signs glosses whose name is not the plain word. */
const GLOSS_TEXT: Record<string, string> = {
  'HE-SHE-IT': 'he', 'CALL-PHONE': 'call', 'HAVE-TO': 'have to', OWIE: 'hurt', SHH: 'quiet',
  TV: 'TV', 'FRENCH-FRIES': 'french fries', 'ICE-CREAM': 'ice cream',
};

/** English text for a gloss, used when the recogniser's output is shown and spoken. */
export function glossToText(gloss: string): string {
  const hit = STARTER_VOCAB.find((v) => v.gloss === gloss);
  if (hit) return hit.text;
  if (GLOSS_TEXT[gloss]) return GLOSS_TEXT[gloss];
  if (gloss.startsWith('FS-')) return gloss.slice(3).toLowerCase();
  return gloss.toLowerCase().replace(/-/g, ' ');
}

export const FINGERSPELL_LABELS = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'].map((c) => `FS-${c}`);
export const GLOSS_PATTERN = /^[A-Z0-9][A-Z0-9-]{0,39}$/;
