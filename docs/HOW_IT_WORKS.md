# How SignBridge AI works (for your presentation)

## 1. The problem
Deaf people struggle to communicate with hearing staff in hospitals and banks. Interpreters are rarely available, and pen and paper is slow and exposes private information.

## 2. The idea in one sentence
A web page that **watches a person sign and speaks it**, and **listens to the reply and signs it back with an avatar**, while keeping the camera video on the user's own computer.

## 3. Direction 1: sign → text and speech

```
webcam → landmarks → features → sign segmenter → neural network → confidence check → text → voice
```

1. **Landmarks.** Google MediaPipe finds 21 points on each hand, the upper body (shoulders, elbows, wrists) and key points on the face (mouth, eyes, eyebrows), 30 times a second, inside the browser.
2. **Features.** Each frame becomes 180 numbers: all points measured *from the shoulders*, in units of shoulder width. This makes the system independent of where the person sits and how far they are from the camera.
3. **Segmenter.** A sign starts when the hands are raised and ends when they have been down for about a third of a second. The recording is trimmed and resampled to exactly 30 frames.
4. **Neural network.** A small LSTM network (TensorFlow.js, running in the browser) reads the 30×180 numbers and outputs a probability for each sign in the vocabulary (about 25 signs: greetings, yes/no, pain, help, doctor, medicine, money, account, thank you…).
5. **Confidence rule.** If the top probability is below the threshold (default 75%), the system **asks the user to confirm** before saying anything. This protects against wrong translations in serious settings.
6. **Output.** Recognised signs form a short sentence, shown as large text and read aloud with the browser's speech synthesis.

## 4. Direction 2: speech or text → sign

```
microphone or keyboard → text → gloss rules → sign plan → avatar + captions
```

1. **Input.** Browser speech recognition (microphone) or typing. Quick phrase buttons for hospital and bank.
2. **Gloss.** Sign languages have their own word order and grammar. Example: "Please take this medicine twice a day" → `MEDICINE TAKE DAY TWO-TIMES`. The translator first looks for an exact phrase in the phrase packs; otherwise it applies rules: remove filler words, map words to signs, put time words first, question words last, object before verb.
3. **Sign plan.** Each gloss word becomes a step. If the sign library has a recording, the avatar performs it; unknown words (names) are **fingerspelled** letter by letter.
4. **Avatar and captions.** Version 1 draws an upper-body avatar that replays recorded motion; captions show the English sentence and highlight the current sign. A 3D avatar can replace it later without changing the rest.

## 5. How the model is built and measured
- **Data:** the team records each sign many times with the built-in Collect tool (landmark numbers only, no video).
- **Training:** a Python script trains the network, using random small changes (scale, rotation, noise, timing) to make it robust.
- **Evaluation:** accuracy is measured on a **test set the model never saw**, and reported with the number of test samples and per-sign results. No accuracy figure is claimed without that measurement.
- **Improvement loop:** users can correct wrong translations; with their consent the correction (landmark numbers only) is saved, reviewed by an admin and added to the next training run.

## 6. Privacy by design
| Data | Where it goes |
|---|---|
| Camera video | Stays in the browser. Never uploaded. |
| Conversation text | Kept in memory only; gone when the page closes. |
| Landmark numbers | Only sent with explicit consent (corrections) or by the team during data collection. |
| Microphone audio | Chrome/Edge's speech recognition uses the vendor's servers; typing avoids this. State this honestly. |

## 7. Requirements traceability
| Requirement | How it is met | Evidence in the demo |
|---|---|---|
| FR1 webcam | `getUserMedia`, one-click Start | Press Start |
| FR2 landmarks + recognition | MediaPipe + TensorFlow.js | Overlay and "Signing detected" |
| FR3 text + speech | Large text + speech synthesis | Sign a word |
| FR4 mic/keyboard | Web Speech API / text box | Speak or type |
| FR5 gloss | Rule-based translator | Gloss line under the message |
| FR6 avatar + captions | Avatar panel | Reply plays with captions |
| FR7 phrase packs | Hospital, Bank packs | Click a phrase |
| FR8 replay + correction | Replay button, Correct dialog, consent | Correct a sign |
| Confidence | Score + confirm card | Simulate low confidence |
| Accessibility | One-click start, high contrast, large text, keyboard, ARIA | Tab through the page |
| Speed | Measured, not assumed | Test checklist, section "Speed" |

## 8. Limitations to state openly
- Recognises **isolated signs** from a **small vocabulary**; not continuous signing or full grammar.
- Accuracy depends on the amount and variety of recorded data (people, sessions, lighting). Single-person data over-estimates accuracy for others.
- Facial grammar (eyebrows, mouth shapes) is only partly captured.
- The avatar replays recordings; it is not a motion-captured 3D interpreter.
- Gloss rules are simplified and need review by a fluent signer.
- Not a replacement for qualified interpreters in medical, legal or financial situations.

## 9. Future work
3D avatar with a full sign library · continuous sign recognition · LLM-assisted translation with privacy safeguards · more signs and languages (including Nigerian Sign Language) with Deaf community involvement · mobile app · user study with Deaf participants.
