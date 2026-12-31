# SignBridge AI

A two-way sign language translator prototype for hospitals and banks, built for a university System Analysis project.

- **Sign → text and speech.** The webcam watches the Deaf user. Hand, body and face landmarks are found in the browser, a small neural network recognises the sign, and the translation appears as large text and is read aloud.
- **Speech or text → sign.** The hearing person speaks or types. The text becomes sign-language gloss (`Please take this medicine twice a day` → `MEDICINE TAKE DAY TWO-TIMES`) and an avatar performs it with captions. Unknown words, such as names, are fingerspelled.

Version 1 runs in a desktop browser (Chrome or Edge recommended) with a webcam. **Target language: ASL** (assumed; see "Choosing the sign language").

---

## 1. Read this first: what works and what you must supply

| Part | Status |
|---|---|
| Webcam, hand/body/face landmarks, overlay, "signing detected", framing and lighting guide | Complete. Uses MediaPipe in the browser. |
| Data-collection tool | Complete. Records labelled landmark sequences. |
| Training pipeline (Keras → TensorFlow.js) | Complete. A model trained on public Kaggle data is included (see below); retrain to add signs. |
| Live recognition, confidence score, confirm-before-speak, text-to-speech | Complete. The included model recognises 265 signs (25 in the default "core" mode); "Testing tools" also simulate recognitions. |
| Continuous signing | Several signs in a row without lowering the hands are split and read in order (Settings → Continuous signing, on by default). |
| Signs → English sentence | Offline grammar rules (PAIN WHERE → "Where is the pain?"); optional AI wording with Gemini or Claude through the backend (Settings → AI sentences, needs an API key on the server). |
| English → gloss | Rule-based, complete for the starter phrases; LLM translator is an interface only. |
| Avatar | **Realistic 3D human** (public-domain MakeHuman model) that performs the 23 known signs from real signers' recorded motion; simple 2D figure as a fallback. Details: `docs/AVATAR.md`. |
| Phrase packs, corrections with consent, admin page | Complete (needs the backend). |

Honest limits:

- **The included model knows 265 signs**, trained on public datasets (all of Google ASL Signs, plus ASL Citizen and WLASL on Kaggle). By default it only answers with the 25 hospital and bank signs (EMERGENCY and ACCOUNT are fingerspelled) and was right **92.9%** of the time on 15 signers it never saw (89% for the previous model). Settings → Sign vocabulary → Extended allows all 265 everyday signs, at **59.3%** on the same people. Live webcam accuracy is not yet measured. Details and how to retrain: `docs/MODEL_KAGGLE_ASL.md`.
- **The avatar knows 265 signs, from real recordings.** Each is the most typical clean recording of that sign in the training data, checked by the recogniser (all recognised correctly; 250 at 90% or more). Each sign's motion is downloaded only when it is played. The motion is smoothed and kept within human joint limits (`docs/AVATAR.md`). Other words show a caption card or are fingerspelled letter by letter (letters have no motion yet). The tracking measures depth roughly, so some hand shapes look softer than a fluent signer's; facial grammar covers question eyebrows and a few sign expressions only. A Deaf signer should review the motions before real use.
- **Continuous signing is new and measured only on stitched recordings.** On sentences built from held-out recordings with no pause between signs, 75% of words come out right (41.5% before) and 50% of whole sentences (21.8% before). Real continuous signing has co-articulation, so live accuracy will be lower. Details: `docs/CONTINUOUS_AND_SENTENCES.md`.
- **Signs → English is not full ASL grammar.** The offline rules cover the hospital/bank vocabulary; the optional AI wording handles more combinations but can still misread meaning, so the signs are always shown under the sentence.
- **Gloss rules and phrase-pack glosses are a prototype simplification.** They must be reviewed by a fluent signer or certified interpreter before real use.
- **Not tested on real hardware by the author of this package.** Logic tests were run (section 8); the browser parts (camera, MediaPipe, TensorFlow.js, speech) and the FastAPI server were not run, because no browser, FastAPI or TensorFlow was available when it was generated. Use the manual checklist in `docs/TEST_CHECKLIST.md` and expect to fix small version-related issues.
- **Do not use it as the only means of communication in a medical or financial situation.**

---

## 2. Architecture

```
 Browser (React + TypeScript)                                       Backend (FastAPI, optional)
┌────────────────────────────────────────────────┐                ┌───────────────────────────┐
│ webcam ─► MediaPipe (hands+pose+face) ─► 180   │                │ phrase packs              │
│           numbers per frame (shoulder-relative)│                │ sign motion library       │
│                │                               │   JSON         │ dataset samples           │
│   segmenter (sign start/end) ─► 30 frames      │ ◄────────────► │ corrections (consent)     │
│                │                               │  (numbers only │ admin endpoints           │
│   TensorFlow.js model ─► sign + confidence     │   no video)    └───────────────────────────┘
│                │                               │
│   confirm if low ─► text ─► speech synthesis   │         Python (offline, on your PC)
│                                                │        ┌───────────────────────────────────┐
│ mic/keyboard ─► text ─► gloss ─► avatar+caption│        │ training/train.py: dataset → Keras │
└────────────────────────────────────────────────┘        │ → evaluation → TensorFlow.js files │
                                                           └───────────────────────────────────┘
```

Why this stack (and what differs from the brief):

- **MediaPipe Tasks Vision, three landmarkers instead of "Holistic".** Google's single Holistic model is not in the Tasks Vision web API, so the app runs the hand, pose and face landmarkers together. The face model runs every 3rd frame to save time.
- **LSTM by default (GRU and Conv1D also available), not a transformer.** TensorFlow.js cannot load attention layers from the Keras format, so a transformer would break browser export. LSTM/GRU are well supported and plenty for 25 isolated signs.
- **One motion format for every avatar.** The 3D human, the 2D figure, the recogniser and the sign library all use the same 180 landmark numbers per frame, so a recorded sign plays on either avatar unchanged.

---

## 3. Requirements

- Node.js 18 or newer (20/22 fine) and npm
- Python 3.11 or 3.12 for the backend; **Python 3.10 or 3.11 for training** (TensorFlow 2.15)
- Chrome or Edge on a laptop/desktop with a webcam (speech recognition works only in Chromium browsers)
- Internet on first run (MediaPipe models and WASM download from a CDN), or run `npm run fetch-assets` once to host them locally

---

## 4. Run it

Open three terminals in the project folder.

**Terminal 1: backend**
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs. Data is stored as JSON in `backend/data/`.
Optional: `SIGNBRIDGE_ADMIN_TOKEN=yourtoken` protects admin/write endpoints (the Admin page has a token box).
Optional, AI sentences: give the backend one AI key before starting it, then tick Settings → AI sentences.
- **Gemini (Google):** create a key at Google AI Studio (https://aistudio.google.com/apikey), then `export GEMINI_API_KEY=...`. Model: `gemini-flash-latest` (change with `SIGNBRIDGE_GEMINI_MODEL`).
- **Claude (Anthropic):**
  ```bash
  ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
  ```
  Model: `claude-opus-5-6` (change with `SIGNBRIDGE_LLM_MODEL`); it needs an organization with 30-day data retention, so under zero data retention set `SIGNBRIDGE_LLM_MODEL=claude-opus-5-5`.

If both are set, Claude is used; force one with `SIGNBRIDGE_LLM_PROVIDER=gemini` (or `anthropic`, or `off`). Without a key the app uses its offline grammar rules. `/api/health` shows `"aiSentences"` and `"aiProvider"`. On Vercel, add the key under the backend project → Settings → Environment Variables, then redeploy. Never commit a key or paste it into chat.

**Terminal 2: frontend**
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

**Terminal 3 (later): training**, see section 6.

The frontend works without the backend (built-in phrase packs); the top-right chip shows the server status.

### First checks (5 minutes)
1. Press **Start camera**. Allow access. After a few seconds you should see yellow hand landmarks and a blue arm skeleton. The green "Signing detected" light turns on when you raise your hands to chest height.
2. Type "Where is the pain?" and press **Sign it**: the avatar signs `PAIN` then `WHERE` and the gloss appears in the conversation.
3. Open **Testing tools** and press "Simulate 92%": the text appears large and is spoken. "Simulate 55%" shows the confirm-before-speak card.

---

## 5. Data: what you need and how to collect it

The recogniser learns only from what you record. Recommended **minimum** for a credible demo with ~25 signs:

| Item | Minimum | Better |
|---|---|---|
| Samples per sign | 30 | 60+ |
| Recording sessions | 2 (different day, clothes, lighting, distance) | 4+ |
| Different people | 1 | 3 or more, including at least one fluent signer |

With the Collect page defaults (2 s countdown + 3 s recording) 25 signs × 30 samples is roughly 75 minutes of recording. A model trained on one person in one session will mostly recognise that person in that session. Say so in your report; it is the main limitation.

**Steps**
1. Start the backend and frontend. Go to **Collect data**. Start the camera.
2. Choose a sign (or type a new capitalised name), set a signer code, press **Record 20/30**. You get a countdown, then 3 seconds to sign; repeat automatically.
3. Sign naturally, starting and ending with hands down. Vary position, speed and distance a little between repeats.
4. Raise your hands to chest height only when signing. Recordings with no raised hands are rejected and retried.
5. Change the **Session id** (press "New") when you change clothes, lighting or day.
6. Optional: after recording a sign, press "Use as the avatar animation for X" so the avatar can perform it.
7. Fingerspelling letters (`FS-A`…`FS-Z`, `FS-0`…`FS-9`) are for the avatar only; they are excluded from training by default.

Recordings are stored as **numbers (landmarks), not video**, in `backend/data/dataset/<SIGN>/<id>.json`.

---

## 6. Train the model and use it

```bash
cd training
python3.11 -m venv .venv            # Python 3.10 or 3.11 only
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py                      # reads ../backend/data/dataset, writes into ../frontend/public/models/signbridge
```

Useful options: `--arch gru|lstm|conv`, `--epochs 200`, `--min-samples 15`, `--data path/to/folder_or_file.json`.
`python train.py --smoke-test` trains on **synthetic** data to check your installation; the result is meaningless.

What the script does: loads and validates samples, drops signs with too few samples, splits train/validation/test per sign, augments **only the training split**, trains with early stopping, evaluates on the untouched **test split**, and writes:

- `frontend/public/models/signbridge/model.json` + weight file(s) + `labels.json` (includes the measured test accuracy and sample counts; the app shows them)
- `training/reports/metrics.md` and `metrics.json` (per-sign precision/recall, confusion matrix)
- `training/artifacts/model.h5` (Keras backup)

**Quote the number from `metrics.md`, together with the number of test samples and a note about how many people and sessions were used.** Samples are split at random, so if one person recorded everything, the figure over-estimates accuracy for new people. Evaluate honestly by also recording a new session (or a new person) *after* training and testing the app on it live.

Reload the browser: the Translator page now loads the model automatically.

**If the TensorFlow.js export fails** (version conflicts are common): the Keras model is already saved. Either run `pip install tensorflowjs==4.17.0 --no-deps` (plus `h5py six packaging`) and retry, or convert with the command the script prints (`tensorflowjs_converter --input_format=keras artifacts/model.h5 ../frontend/public/models/signbridge`), or train in Google Colab and copy the output folder. After a manual conversion, copy `labels.json` from the script output or re-run `python train.py`; the model folder must contain `model.json`, weights and `labels.json`.

Confidence note: the percentage is the model's softmax probability. It is a useful signal, but **not a calibrated probability**; it can be over-confident on signs it has never seen.

---

## 7. How each requirement is met

| Req | Where |
|---|---|
| FR1 webcam | `hooks/useWebcam.ts`, `components/WebcamPanel.tsx` |
| FR2 landmarks + recognition | `lib/vision.ts`, `lib/features.ts`, `lib/segmenter.ts`, `lib/recognizer.ts`, `training/` |
| FR3 text + speech | `pages/TranslatorPage.tsx`, `lib/speech.ts` (`WebSpeechOutput`) |
| FR4 mic or keyboard | `components/InputBar.tsx`, `lib/speech.ts` (`WebSpeechInput`) |
| FR5 gloss | `lib/gloss.ts` (rules, phrase lookup, `GlossTranslator` interface) |
| FR6 avatar + captions | `components/AvatarPanel.tsx`, `components/Avatar3D.tsx`, `lib/retarget.ts`, `lib/avatarDraw.ts`, `planSigns` in `gloss.ts`, `public/signs/` (index + one motion file per sign) |
| FR7 phrase packs | `components/PhrasePacks.tsx`, backend `seed.py`, Admin page |
| FR8 replay + corrections with consent | `Transcript` replay/correct, `CorrectionDialog`, `/api/corrections` (rejects without consent) |
| Confidence + confirm-before-speak | `components/ConfirmCard.tsx`, threshold in Settings (default 75%) |
| Framing and lighting guide | `WebcamPanel.tsx` (live hints + tips) |
| Accessibility | one-click start, 18 px base text, high-contrast dark theme, skip link, ARIA live regions, native `<dialog>`, keyboard focus rings, reduced-motion |
| Speed (< ~2 s) | Not assumed; measure it (see `docs/TEST_CHECKLIST.md`). The app shows model inference time. |

---

## 8. Tests

```bash
cd frontend && npm test            # vitest: features, segmenter, gloss rules (22 tests)
cd backend  && pytest -q           # API tests (needs: pip install -r requirements.txt)
cd training && pytest -q           # data pipeline tests (6 tests, NumPy only)
```
Manual tests: `docs/TEST_CHECKLIST.md`. Presentation material: `docs/HOW_IT_WORKS.md`.

Already run when this package was generated: the 22 frontend logic tests (with a small test shim, not the real vitest), the 6 training tests, a strict TypeScript check of the library code, and storage/validation checks for the backend. **Not run:** the full frontend build, the FastAPI endpoint tests, model training/export, anything involving a browser.

---

## 9. Extending it

- **Another 3D model.** Replace `frontend/public/avatar/avatar.glb` with any humanoid that has a Mixamo-style skeleton (see `docs/AVATAR.md`).
- **More avatar signs.** Train a new sign, then rebuild the built-in sign library (`docs/AVATAR.md`), or record one on the Collect page and press "Use as the avatar animation".
- **Cloud speech.** Implement `SpeechInput` / `SpeechOutput` (`lib/speech.ts`) and change `lib/services.ts`.
- **AI translation of staff replies (built in).** With the AI setting on, `POST /api/gloss` asks Gemini or Claude to put the reply into ASL order using only the app's signs (see `docs/CONTINUOUS_AND_SENTENCES.md`, section "Staff replies").
- **More signs.** Add them to `STARTER_VOCAB` in `frontend/src/config.ts` (the Collect page and UI pick them up), record data, retrain.
- **Fully offline.** `npm run fetch-assets`, then `VITE_MEDIAPIPE_LOCAL=true` in `frontend/.env.local`.
- **Phone version.** The same MediaPipe/TensorFlow.js code runs in mobile browsers; layout and performance need work.

### Choosing the sign language
The brief left this open, so **ASL is assumed**. Nothing in the code is ASL-specific except the starter vocabulary, the gloss rules and the phrase-pack glosses. For Nigerian Sign Language or another language, replace those three, record your own data with a fluent signer (public datasets for many sign languages are small or absent), and set `LANGUAGE` in `config.ts`.

---

## 10. Privacy

- Video is processed in the browser and never uploaded. Only landmark **numbers** may be sent to the backend, and only (a) when you use the Collect page or (b) when you tick the consent box in Settings and correct a sign.
- No conversation text, name, IP address or user id is stored. The transcript lives in memory and disappears when the page closes.
- **Caveat:** in Chrome and Edge the *browser's* speech recognition (microphone button) sends audio to the browser vendor's servers. Typing avoids this. Speech synthesis (reading aloud) is local. MediaPipe model files and WASM are downloaded from Google/jsDelivr unless you run `npm run fetch-assets`.
- Corrections can be wrong; the Admin page lets you review them before adding them to the training data.
- **AI sentences** (off by default): when ticked, the recognised sign words (e.g. `PAIN WHERE`) are sent to the backend, which sends them to the configured AI provider (Google's Gemini API or Anthropic's Claude API) to word the sentence. Gemini's free tier allows Google to use the submitted text to improve its products, so use a paid tier for real deployments. No video, landmarks, names or conversation history are sent. Leave it off, or run the backend without an API key, to keep everything on the machine.

---

## 11. Project layout

```
signbridge-ai/
├─ README.md
├─ docs/                 HOW_IT_WORKS.md (presentation), TEST_CHECKLIST.md, MODEL_KAGGLE_ASL.md, CONTINUOUS_AND_SENTENCES.md
├─ frontend/             React + TS + Vite + Tailwind
│  └─ src/
│     ├─ config.ts       constants, vocabulary (keep in sync with training/config.py)
│     ├─ lib/            features, segmenter, vision, recognizer, gloss, speech, api, avatarDraw, retarget (3D avatar)
│     ├─ hooks/          useWebcam, useVisionLoop, useRecognizer, useSettings
│     ├─ components/     WebcamPanel, AvatarPanel, Avatar3D, Transcript, InputBar, PhrasePacks, ConfirmCard ...
│     └─ pages/          TranslatorPage, CollectPage, AdminPage
├─ backend/              FastAPI (app/, tests/, data/)
└─ training/             train.py, data.py, model.py, export.py, tests/
```

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| Camera blocked | Click the camera icon in the address bar → allow. Use `http://localhost:5173` (or https). |
| "Loading detectors…" never finishes | Check internet (CDN) or use `npm run fetch-assets`. Open the browser console for the error. |
| Very slow / low fps | Close other tabs, use Chrome, ensure hardware acceleration is on. GPU delegate falls back to CPU automatically. |
| Hands not detected | More light in front of you, plain background, hands inside the picture. |
| "No trained model" | The model files in `frontend/public/models/signbridge/` are missing; pull them again or retrain (section 6). |
| Model loads but recognises nothing correctly | Too little or too uniform data. Record more, from more sessions/people. |
| Speech button disabled | Use Chrome or Edge. |
| `pip install tensorflow==2.15.1` fails | You are on Python 3.12+. Use 3.10 or 3.11. |
| Backend chip says "offline" | Start `uvicorn` on port 8000, or set `VITE_API_URL`. CORS allows `localhost:5173` by default (`SIGNBRIDGE_CORS` to change). |
