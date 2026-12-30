/**
 * One place that creates the swappable services. To use a cloud speech service or another gloss
 * translator, change ONLY this file (the UI depends on the interfaces, not the classes).
 */
import { RuleBasedGlossTranslator, type GlossTranslator } from './gloss';
import { WebSpeechInput, WebSpeechOutput, type SpeechInput, type SpeechOutput } from './speech';

export const stt: SpeechInput = new WebSpeechInput('en-US');
export const tts: SpeechOutput = new WebSpeechOutput();
/** Offline English -> gloss rules. With the AI setting on, translateStaff() (gloss.ts) tries the server's AI first. */
export const translator: GlossTranslator = new RuleBasedGlossTranslator();
