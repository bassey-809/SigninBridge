import { describe, expect, it, vi } from 'vitest';
import { buildSentence, ruleSentence } from './sentence';
import { api } from './api';

describe('ruleSentence (offline signs -> English)', () => {
  const cases: [string, string][] = [
    ['HELLO', 'Hello.'],
    ['HELLO NAME WHAT', 'Hello. What is your name?'],
    ['NAME FS-A FS-N FS-N', 'My name is Ann.'],
    ['NO UNDERSTAND', "I don't understand."],
    ['UNDERSTAND NO', "I don't understand."],
    ['PAIN WHERE', 'Where is the pain?'],
    ['DOCTOR WHERE', 'Where is the doctor?'],
    ['WHERE HOSPITAL', 'Where is the hospital?'],
    ['MEDICINE WHAT', 'What medicine?'],
    ['PAIN', 'I am in pain.'],
    ['SICK TODAY', 'I am sick today.'],
    ['SICK DOCTOR WHERE', 'I am sick. Where is the doctor?'],
    ['HELP PLEASE', 'I need help, please.'],
    ['WATER PLEASE', 'I need water, please.'],
    ['DOCTOR', 'I need a doctor.'],
    ['NURSE PLEASE', 'I need a nurse, please.'],
    ['EMERGENCY', 'This is an emergency.'],
    ['WAIT PLEASE', 'Please wait.'],
    ['YES THANK-YOU', 'Yes. Thank you.'],
    ['NO', 'No.'],
    ['BANK ACCOUNT', 'Bank account.'],
    ['SORRY GOODBYE', 'Sorry. Goodbye.'],
  ];
  it.each(cases)('%s -> %s', (glosses, english) => {
    expect(ruleSentence(glosses.split(' '))).toBe(english);
  });
});

describe('buildSentence', () => {
  it('uses the AI answer when enabled and available', async () => {
    const spy = vi.spyOn(api, 'sentence').mockResolvedValue({ text: 'Where does it hurt?', source: 'ai' });
    expect(await buildSentence(['PAIN', 'WHERE'], true)).toEqual({ text: 'Where does it hurt?', source: 'ai' });
    spy.mockRestore();
  });
  it('falls back to the rules when the server has no AI', async () => {
    const spy = vi.spyOn(api, 'sentence').mockRejectedValue(new Error('503'));
    expect(await buildSentence(['PAIN', 'WHERE'], true)).toEqual({ text: 'Where is the pain?', source: 'rules' });
    spy.mockRestore();
  });
  it('never calls the server when AI is off', async () => {
    const spy = vi.spyOn(api, 'sentence');
    expect((await buildSentence(['HELP'], false)).source).toBe('rules');
    expect(spy).not.toHaveBeenCalled();
    spy.mockRestore();
  });
});
