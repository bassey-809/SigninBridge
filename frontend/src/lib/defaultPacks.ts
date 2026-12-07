/**
 * Offline fallback copy of the starter phrase packs (the backend's seed.py is the source of truth
 * when the server is running). Gloss lines must be reviewed by a fluent signer before real use.
 */
import type { Phrase, PhrasePack } from '../types';

const p = (id: string, text: string, gloss: string, side: Phrase['side'] = 'staff'): Phrase => ({ id, text, gloss, side });

export const DEFAULT_PACKS: PhrasePack[] = [
  {
    id: 'hospital', name: 'Hospital',
    phrases: [
      p('h-pain-where', 'Where is the pain?', 'PAIN WHERE'),
      p('h-allergies', 'Do you have allergies?', 'YOU ALLERGY HAVE'),
      p('h-medicine', 'Please take this medicine twice a day', 'MEDICINE TAKE DAY TWO-TIMES'),
      p('h-doctor-now', 'The doctor will see you now', 'NOW DOCTOR SEE YOU'),
      p('h-understand', 'Do you understand?', 'YOU UNDERSTAND'),
      p('h-wait', 'Please wait here', 'PLEASE WAIT HERE'),
      p('h-name', 'What is your name?', 'YOUR NAME WHAT'),
      p('s-need-doctor', 'I need a doctor', 'ME NEED DOCTOR', 'signer'),
      p('s-in-pain', 'I am in pain', 'ME PAIN', 'signer'),
      p('s-allergy', 'I have an allergy', 'ME ALLERGY HAVE', 'signer'),
      p('s-repeat', 'Please repeat that', 'PLEASE AGAIN', 'signer'),
      p('s-interpreter', 'I am Deaf. I need an interpreter', 'ME DEAF ME NEED INTERPRETER', 'signer'),
    ],
  },
  {
    id: 'bank', name: 'Bank',
    phrases: [
      p('b-help', 'How can I help you?', 'ME HELP YOU HOW'),
      p('b-sign-here', 'Please sign here', 'PLEASE SIGN HERE'),
      p('b-id', 'Please show your ID', 'YOUR ID SHOW PLEASE'),
      p('b-wait', 'Please wait a moment', 'PLEASE WAIT'),
      p('b-understand', 'Do you understand?', 'YOU UNDERSTAND'),
      p('s-open-account', 'I want to open an account', 'ME WANT OPEN ACCOUNT', 'signer'),
      p('s-withdraw', 'I want to withdraw money', 'ME WANT MONEY TAKE-OUT', 'signer'),
      p('s-deposit', 'I want to deposit money', 'ME WANT MONEY PUT-IN', 'signer'),
      p('s-need-help', 'I need help', 'ME NEED HELP', 'signer'),
      p('s-interpreter', 'I am Deaf. I need an interpreter', 'ME DEAF ME NEED INTERPRETER', 'signer'),
    ],
  },
];
