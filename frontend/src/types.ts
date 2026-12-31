/** Shared types for the whole front end. */

/** One MediaPipe landmark (coordinates normalised 0..1 across the image). */
export interface Landmark { x: number; y: number; z: number; visibility?: number }

/** Raw detector output for one video frame. */
export interface RawFrame {
  pose: Landmark[] | null;     // 33 body landmarks
  hands: Landmark[][];         // 0-2 hands, 21 landmarks each
  face: Landmark[] | null;     // 478 face landmarks
}

/** Model input for one frame: FEATURE_DIM numbers plus "hands are raised" flag. */
export interface FeatureFrame { f: number[]; hands: boolean }

export interface Prediction { gloss: string; confidence: number }

export interface Phrase { id: string; text: string; gloss: string; side: 'staff' | 'signer' }
export interface PhrasePack { id: string; name: string; phrases: Phrase[] }

/** One word of sign-language gloss. known=false means "not in our lexicon" -> fingerspell. */
export interface GlossToken { gloss: string; known: boolean }

/** One step the avatar performs. frames=null means "no motion recorded yet" (a caption card is shown). */
export interface PlayItem { kind: 'sign' | 'letter'; gloss: string; caption: string; frames: number[][] | null }

/** A sign recognised from the webcam. */
export interface RecognisedSign {
  gloss: string;
  confidence: number;
  sequence: number[][];          // SEQ_LEN x FEATURE_DIM, kept in memory only (for replay and consented corrections)
  alternatives: Prediction[];
  lookalike?: string;            // a look-alike sign that was close behind, so we ask first
  corrected?: boolean;
}

export interface TranscriptEntry {
  id: string;
  side: 'signer' | 'staff';
  text: string;
  time: number;
  gloss?: string[];
  signs?: RecognisedSign[];
  items?: PlayItem[];
  /** Signed entry: how its English was made. Staff entry: how its gloss was made. Rules, or the server's AI. */
  source?: 'rules' | 'ai';
}

export interface Settings {
  threshold: number;   // below this confidence we ask before speaking
  speak: boolean;      // read recognised text aloud
  rate: number;        // speech rate
  consent: boolean;    // allow anonymous corrections to be sent to the backend for retraining
  overlay: boolean;    // draw landmarks over the webcam image
  continuous: boolean;  // read several signs made without a pause (no need to drop the hands between signs)
  aiSentences: boolean; // ask the server's AI (Gemini or Claude) to word signed sentences; sends gloss words only
  avatar3d: boolean;    // realistic 3D avatar (falls back to the simple 2D figure without WebGL)
  vocabulary: 'core' | 'extended'; // which recognition model: core hospital/bank signs, or ~270 everyday signs
}
