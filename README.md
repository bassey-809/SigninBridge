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
| Training pipeline (Keras → TensorFlow.js) | Complete. **You must record the data and run it.** |
| Live recognition, confidence score, confirm-before-speak, text-to-speech | Complete once a model is exported. Before that, "Testing tools" simulate recognitions. |
| English → gloss | Rule-based, complete for the starter phrases; LLM translator is an interface only. |
| Avatar | **2D skeleton avatar** that replays *your own recorded signs*. It is not a 3D character (see section 9). |
| Phrase packs, corrections with consent, admin page | Complete (needs the backend). |

Honest limits:

- **Only a small demo model is included** (HELLO, THANK-YOU, I-LOVE-YOU; see section 6a). Real accuracy depends entirely on the data you train on. Section 5 says how much and what kind.
- **No sign motion library is included.** I cannot invent correct sign movements. Until you record signs (Collect page → "Use as the avatar animation"), the avatar shows a large caption card for each sign and fingerspells names letter by letter (letters also need recording to animate).
- **The recogniser handles isolated signs**, not continuous signing or full sentences. Several signs in a row are joined into a short English sentence. It is not full ASL grammar.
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
- **Placeholder avatar before 3D.** Behind a one-component interface (`AvatarCanvas`), so a React Three Fiber avatar can replace it.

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
2. Type "Where is the pain?" and press Send: the avatar panel shows `PAIN` and `WHERE` captions and the gloss appears in the conversation.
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

## 6a. Demo model included, and training without TensorFlow

**A small demo model ships in `frontend/public/models/signbridge/`**, so the Translator page recognises three signs
right away: **HELLO**, **THANK-YOU** and **I-LOVE-YOU**. It was trained on 90 public sample recordings (30 per sign,
one signer, landscape webcam) from the "MP_Data" folder of github.com/matt-user/sign_language_detection, converted with
the same feature code the app uses. Test accuracy was 12/12 on held-out recordings **of that same person**, so expect
lower accuracy for other people. It is a demonstration, not a validated recogniser. How to sign for it:

| Sign | What the recordings show |
|---|---|
| HELLO | one hand raised beside the forehead, moving outward (salute / wave) |
| THANK-YOU | both hands at chin/chest height, moving forward and down |
| I-LOVE-YOU | one hand held up to the side at head height, thumb, index and little finger up |

Start with hands down, sign at a steady pace, then lower your hands so the app knows the sign has ended.
Any other movement is still forced into one of these three words; the confidence score and confirm-before-speak help.
Training your own model (sections 5, 6, 6b) replaces it.

**`training/train_lite.py`** trains a smaller network with NumPy only and exports the same browser files, so it works
on any Python 3 version without TensorFlow (`pip install numpy`). Same `--data` options as `train.py`:
```bash
python train_lite.py                                   # your recordings
python train_lite.py --data kaggle_asl.npz --split-by-signer
```
It suits a handful of clearly different signs; for larger vocabularies use the LSTM in `train.py`.

---

## 6b. Train on the Kaggle ASL dataset (no recording needed)

Google's *Isolated Sign Language Recognition* competition published MediaPipe landmarks for about
94,000 short clips of **250 ASL signs by 21 Deaf signers**. `training/import_kaggle.py` converts them
into exactly the numbers the app computes from the webcam (`training/kaggle_features.py` is a copy of
`frontend/src/lib/features.ts`, and a test checks the two agree), so the model works in the browser.

**What it covers.** The vocabulary comes from a children's word list. The default import takes the 42
signs most useful here, mapped to the app's glosses:

- from the starter vocabulary: HELLO, GOODBYE (`bye`), YES, NO, PLEASE, THANK-YOU, SICK, WATER, WAIT, WHERE, and PAIN (Kaggle `owie`, the ASL sign HURT)
- extra: HUNGRY, THIRSTY, DRINK, FOOD, FINE, BAD, SLEEP, SAD, HAPPY, TIME, NOW, LATER, TOMORROW, YESTERDAY, WHO, WHY, HOME, POLICE, CALL, MOM, DAD, FINISH, HEAD, EAR, EYE, MOUTH, NOSE, TOOTH, ARM, FEET, HOT

**Not in the dataset:** DOCTOR, NURSE, MEDICINE, HOSPITAL, MONEY, BANK, ACCOUNT, HELP, EMERGENCY and the
other hospital/bank signs. Record those yourself (section 5) and train on both sources together.

### Steps (Windows PowerShell, from the project folder)

1. **Get the data** (free Kaggle account). Open https://www.kaggle.com/competitions/asl-signs, press
   **Join Competition** / accept the rules (read them: they say how the data may be used). Then create an API token
   (Kaggle → Settings → API → *Create New Token*) and put the downloaded `kaggle.json` in `C:\Users\<you>\.kaggle\`.
   ```powershell
   cd training
   .venv\Scripts\activate                 # the Python 3.10/3.11 training environment from section 6
   pip install -r requirements.txt kaggle
   kaggle competitions download -c asl-signs   # about 40 GB; do NOT unzip it
   ```
   Or download the zip from the competition's **Data** tab in the browser. Free disk space needed: ~45 GB.
2. **Convert** (reads the zip directly; roughly 10 to 40 minutes depending on the PC):
   ```powershell
   python import_kaggle.py --source asl-signs.zip
   ```
   This writes `training/kaggle_asl.npz` (a few hundred MB). Options: `--list-signs` shows all 250 signs,
   `--signs hello,yes,no,owie` picks your own, `--signs all` takes everything, `--max-per-sign 150` is a quick test.
3. **Train:**
   ```powershell
   python train.py --data kaggle_asl.npz --mirror --split-by-signer --aug-factor 1
   # Kaggle data + your own recordings (needed for DOCTOR, MEDICINE, BANK ...):
   python train.py --data kaggle_asl.npz ..\backend\data\dataset --mirror --split-by-signer --aug-factor 1
   ```
   `--mirror` adds left/right mirrored copies of the training clips (left-handed signers, mirrored cameras).
   `--split-by-signer` keeps whole people out of training and tests on them, so the reported accuracy is for
   **people the model has never seen**. This is the honest number to quote. Training on ~16,000 clips takes
   longer than on your own recordings; `--arch gru` is a little faster. `--aug-factor 1` keeps memory use to about 2 GB:
   the Kaggle data already varies a lot, and the default (6 extra copies) would need over 6 GB of RAM.
4. Reload the browser. The Translator page loads the new model.

### Known differences between the Kaggle data and your webcam (expect lower live accuracy than the test score)

- **Image shape.** The Kaggle clips are portrait phone selfies; your webcam is landscape. MediaPipe stores x and y
  as fractions of width and height, so the importer converts with `--aspect 0.75` (3:4 portrait, the best public
  estimate). If live recognition is poor, try re-importing with `--aspect 0.5625` (9:16).
- **One hand on the phone.** Many signers held the phone with one hand, so some two-handed signs were signed with one.
- **Distance and angle.** Phone held close vs. a laptop camera further away. The shoulder-based normalisation
  removes most of this, not all of it.
- **Different MediaPipe models.** The dataset used MediaPipe Holistic; the app uses the separate hand, pose and face
  landmarkers. Points and index numbers are the same, but the detectors differ slightly.

Adding 20 to 30 of your own recordings per sign (section 5) on top of the Kaggle data is the best fix for all four.

---

## 7. How each requirement is met

| Req | Where |
|---|---|
| FR1 webcam | `hooks/useWebcam.ts`, `components/WebcamPanel.tsx` |
| FR2 landmarks + recognition | `lib/vision.ts`, `lib/features.ts`, `lib/segmenter.ts`, `lib/recognizer.ts`, `training/` |
| FR3 text + speech | `pages/TranslatorPage.tsx`, `lib/speech.ts` (`WebSpeechOutput`) |
| FR4 mic or keyboard | `components/InputBar.tsx`, `lib/speech.ts` (`WebSpeechInput`) |
| FR5 gloss | `lib/gloss.ts` (rules, phrase lookup, `GlossTranslator` interface) |
| FR6 avatar + captions | `components/AvatarPanel.tsx`, `lib/avatarDraw.ts`, `planSigns` in `gloss.ts` |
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
cd training && pytest -q           # data pipeline, Kaggle importer, lite trainer (17 tests, NumPy only)
```
Manual tests: `docs/TEST_CHECKLIST.md`. Presentation material: `docs/HOW_IT_WORKS.md`.

Already run when this package was generated: the 22 frontend logic tests (with a small test shim, not the real vitest), the 6 training tests, a strict TypeScript check of the library code, and storage/validation checks for the backend. **Not run:** the full frontend build, the FastAPI endpoint tests, model training/export, anything involving a browser.

---

## 9. Extending it

- **3D avatar.** Replace `AvatarCanvas` (props: one 180-number `frame`) with a React Three Fiber component and map landmarks to a rigged humanoid's bones. The sign library format and playback timing do not change.
- **Cloud speech.** Implement `SpeechInput` / `SpeechOutput` (`lib/speech.ts`) and change `lib/services.ts`.
- **LLM gloss.** Implement a server endpoint, use `LlmGlossTranslator` + `FallbackGlossTranslator` in `lib/services.ts`. Keep API keys on the server; note that text then leaves the device.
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

---

## 11. Project layout

```
signbridge-ai/
├─ README.md
├─ docs/                 HOW_IT_WORKS.md (presentation), TEST_CHECKLIST.md
├─ frontend/             React + TS + Vite + Tailwind
│  └─ src/
│     ├─ config.ts       constants, vocabulary (keep in sync with training/config.py)
│     ├─ lib/            features, segmenter, vision, recognizer, gloss, speech, api, avatarDraw
│     ├─ hooks/          useWebcam, useVisionLoop, useRecognizer, useSettings
│     ├─ components/     WebcamPanel, AvatarPanel, Transcript, InputBar, PhrasePacks, ConfirmCard ...
│     └─ pages/          TranslatorPage, CollectPage, AdminPage
├─ backend/              FastAPI (app/, tests/, data/)
└─ training/             train.py, data.py, model.py, export.py, import_kaggle.py, kaggle_features.py, tests/
```

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| Camera blocked | Click the camera icon in the address bar → allow. Use `http://localhost:5173` (or https). |
| "Loading detectors…" never finishes | Check internet (CDN) or use `npm run fetch-assets`. Open the browser console for the error. |
| Very slow / low fps | Close other tabs, use Chrome, ensure hardware acceleration is on. GPU delegate falls back to CPU automatically. |
| Hands not detected | More light in front of you, plain background, hands inside the picture. |
| "No trained model" | The demo model files are missing from `frontend/public/models/signbridge/`; pull again or train (section 6). |
| Model loads but recognises nothing correctly | Too little or too uniform data. Record more, from more sessions/people. |
| Speech button disabled | Use Chrome or Edge. |
| `pip install tensorflow==2.15.1` fails | You are on Python 3.12+. Use 3.10 or 3.11. |
| Backend chip says "offline" | Start `uvicorn` on port 8000, or set `VITE_API_URL`. CORS allows `localhost:5173` by default (`SIGNBRIDGE_CORS` to change). |
