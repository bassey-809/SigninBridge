/**
 * One place that creates the swappable services. To use a cloud speech service or an LLM gloss
 * translator later, change ONLY this file (the UI depends on the interfaces, not the classes).
 */
import { RuleBasedGlossTranslator, type GlossTranslator } from './gloss';
import { WebSpeechInput, WebSpeechOutput, type SpeechInput, type SpeechOutput } from './speech';

export const stt: SpeechInput = new WebSpeechInput('en-US');
export const tts: SpeechOutput = new WebSpeechOutput();
export const translator: GlossTranslator = new RuleBasedGlossTranslator();
// Example of the LLM upgrade path (needs your own server):
// export const translator = new FallbackGlossTranslator(new LlmGlossTranslator('/api/gloss'), new RuleBasedGlossTranslator());
