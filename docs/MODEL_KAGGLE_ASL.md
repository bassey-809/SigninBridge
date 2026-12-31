# The sign model: 265 signs trained on public data

The model in `frontend/public/models/signbridge/` was trained only on public ASL datasets from Kaggle.
Nobody on the team had to record anything. It knows **265 signs**: the whole Google ASL Signs
vocabulary (250 everyday signs) plus the hospital and bank signs. EMERGENCY and ACCOUNT are not in any
dataset with enough examples; the app fingerspells them.

The app has two vocabulary settings (Settings → Recognition → Sign vocabulary), both using this one model:

- **Core: hospital and bank** (default): only the 25 signs in labels.json `core` may be answered
  (HELLO, GOODBYE, YES, NO, PLEASE, THANK-YOU, SORRY, HELP, PAIN, DOCTOR, NURSE, MEDICINE, HOSPITAL,
  WATER, MONEY, BANK, UNDERSTAND, NAME, WHERE, WHAT, SICK, TODAY, WAIT, YOU, HOW). The other signs'
  scores are set to zero, which makes it far more accurate.
- **Extended: everyday signs**: all 265 signs, for more words with more mistakes.

## Where the data came from

| Dataset (Kaggle) | What it is | Signs used | Samples |
|---|---|---|---|
| Google *Isolated Sign Language Recognition* (`asl-signs`) | MediaPipe landmarks from phone video, 21 Deaf signers | all 250 | 83,939 (of 94,477; 10,538 never had the hands at signing height) |
| *ASL Citizen* (`abd0kamel/asl-citizen`) | **Webcam** videos, 52 Deaf signers: closest to how the app is used | 25 | 926 |
| *WLASL* (`risangbaskoro/wlasl-processed`) | Older web videos, many signers | 23 | 185 |

The full Google set was streamed out of Kaggle's 40 GB zip one recording at a time and converted on the
spot (`training/fetch_kaggle_asl_full.py`), leaving ~3 GB of numbers. That is too big for the
repository, so `training/data/signbridge_training_data.zip` still holds only the earlier 4,400-sample
subset; run the script to rebuild the rest. ASL Citizen has two ways to sign DOCTOR, HOSPITAL, MONEY,
WHAT and HOW; both are trained under the same word.

## How good is it

Measured the honest way: **15 people were kept out of training completely** (4 of Google's signers and
ASL Citizen's own test signers; `training/split_holdout.py`), and the model was tested on their
recordings. The shipped model is exactly the one tested (it never saw those 15 people either).
`training/eval_holdout.py` recomputes these figures and stores them in labels.json, where the app shows
them as "Accuracy, new signers".

| Test (people the model never saw) | Samples | Accuracy | Confident answers (≥ 75 %) |
|---|---|---|---|
| **Core vocabulary (25 signs)** | 1,036 | **93.5 %** | 94 % of answers, 96.9 % right |
| **Extended vocabulary (265 signs)** | 16,960 | **60.9 %** | 59 % of answers, 81.0 % right |
| Same model before the NURSE fine-tune (below) | | 92.9 % / 59.3 % | |
| Previous model (23 signs, Dec 2026), same 15 people | 1,000 | 89.0 % | 93 % of answers, 91.8 % right |

The extra Google data makes the core signs better (89.0 % → 92.9 % before the fine-tune), even though the model now knows
ten times as many signs. A separate small model trained only on the 25 core signs scored 87.0 %, so the
big model with a restricted vocabulary is used instead.

Per sign in core mode (recall on the held-out people):
1.00 HELP, HOW, MONEY, SORRY, UNDERSTAND, WATER · 0.99 SICK · 0.97 NO · 0.96 PLEASE, WAIT · 0.94 YES ·
0.93 BANK, NAME, PAIN · 0.92 MEDICINE · 0.91 THANK-YOU, TODAY, YOU · 0.90 GOODBYE, HELLO, WHERE ·
0.89 HOSPITAL · 0.83 NURSE · 0.76 DOCTOR (mostly read as MEDICINE), WHAT.
Some signs have only 11–25 test samples, so each per-sign figure can be off by ±10 points.

**NURSE vs DOCTOR.** Both tap the wrist; only the hand shape differs (N vs D/flat hand), and NURSE had
only 24 training recordings. The first 265-sign model read NURSE right only half the time (3 of 12 as
DOCTOR, 2 of 25 DOCTOR as NURSE). Fixes:
1. `training/finetune.py`: 4 more epochs from that model, NURSE weighted ×4 and DOCTOR/MEDICINE ×1.5.
   NURSE 0.50 → 0.83, DOCTOR unchanged at 0.76, PAIN 0.79 → 0.93, WHAT 0.84 → 0.76; NURSE↔DOCTOR
   mix-ups on the held-out people 5 → 1 (and that one is below the confidence threshold).
2. In the app, a "look-alike" rule (`LOOKALIKE_PAIRS` in `frontend/src/config.ts`): if the answer is
   NURSE or DOCTOR and the other is at least 10 % behind, the app asks "Did you sign …?" even above the
   threshold. It asks in 0.4 % of signs; with the old model it caught both confident swaps.
A separate hand-shape classifier for the pair was also tried (95 % on its own, but only +1 sign on top
of the fine-tune) and left out to keep a single model in the browser.

In extended mode many signs look alike with landmarks alone (e.g. AFTER/THERE, YES/SHOE), and the
model is small enough to run in a browser (an LSTM, 2 MB), so expect mistakes; the app asks for
confirmation below the confidence threshold.

Limits to state in a report: isolated signs (continuous signing is decoded from them, see
`docs/CONTINUOUS_AND_SENTENCES.md`); the data is from fluent Deaf signers, so learners who sign less
precisely will score lower; live accuracy with your webcam has not been measured yet (see
`docs/TEST_CHECKLIST.md`).

## How the data was converted

Every source goes through the **same feature code as the browser** (`extractFeatures`,
`trimToActive`, `resampleNearest` in `frontend/src/lib/features.ts`, ported to Python in
`training/convert_kaggle_asl.py`): 180 shoulder-relative numbers per frame, trimmed to the
raised-hands part, resampled to 30 frames.

- **Kaggle landmark files** (`convert_kaggle_asl.py`): already MediaPipe points. The files do not
  store the video size; the width/height ratio (0.82, portrait) was estimated from the data (real hand
  bones have a fixed length; all 21 signers gave 0.76–0.88). 394 of 3,771 recordings were dropped
  because the hands never reached signing height, exactly as the app would drop them.
- **Videos** (`extract_video_landmarks.py`): the same three MediaPipe detectors as the app
  (hands ×2, pose lite, face every 3rd frame) run over each video.

Training options: `--mirror` (half the augmented copies are flipped left/right, for left-handed
signers), `--balance` (signs with ~30 samples count as much as signs with ~370) and `--units`
(model width: 96 for ~25 signs, 192 for the 265-sign model).

## Retrain or add signs

The 265-sign model (about 2 hours to download, 1 hour to train on 4 CPU cores):

```bash
cd training
python fetch_kaggle_asl_full.py --out ~/asl/fullconv
python split_holdout.py --google ~/asl/fullconv --citizen ~/asl/asl_citizen \
    --citizen-test ~/asl/ASL_Citizen/splits/test.csv --wlasl ~/asl/wlasl --out ~/asl/final
python train.py --data ~/asl/final/train --mirror --balance --units 192 --aug-factor 1 --batch 128 \
    --val 0.08 --test 0.04
python finetune.py --model artifacts/model.h5 --labels ../frontend/public/models/signbridge/labels.json \
    --data ~/asl/final/train --out ~/asl/m270ft --boost NURSE=4 DOCTOR=1.5 MEDICINE=1.5
python eval_holdout.py --model ~/asl/m270ft/model.h5 --labels ../frontend/public/models/signbridge/labels.json \
    --data ~/asl/final/holdout --core-from core_labels.json   # a labels.json listing the core signs
python build_avatar_library.py --zip ~/asl/final/train      # avatar motions for every sign
cd ../frontend && npx vite-node scripts/build-avatar-library.ts
```

The small 23-sign model from the repository's own data:

```bash
cd training
unzip data/signbridge_training_data.zip -d data
python train.py --data data --mirror --balance     # writes the model into the app
```

Add more signs from ASL Citizen (2,731 signs; needs a Kaggle API token, see the script's help):

```bash
python add_kaggle_signs.py --search coffee card
python add_kaggle_signs.py --signs COFFEE CREDITCARD=CREDIT-CARD --out data/asl_citizen
python train.py --data data --mirror --balance
```

Then add the new words to `STARTER_VOCAB` in `frontend/src/config.ts`.

Licences: each dataset has its own terms on Kaggle (ASL Citizen and WLASL are for research and
education). Check them before any use beyond this university project.
