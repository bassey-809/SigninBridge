# The sign model: 23 signs trained on public data

The model in `frontend/public/models/signbridge/` was trained only on public ASL datasets from Kaggle.
Nobody on the team had to record anything. It recognises **23 of the 25 starter signs**.
EMERGENCY and ACCOUNT are not in any of the datasets with enough examples; the app fingerspells them.

## Where the data came from

| Dataset (Kaggle) | What it is | Signs used | Samples |
|---|---|---|---|
| Google *Isolated Sign Language Recognition* (`asl-signs`) | MediaPipe landmarks from phone video, 21 Deaf signers | 10 | 3,377 |
| *ASL Citizen* (`abd0kamel/asl-citizen`) | **Webcam** videos, 52 Deaf signers: closest to how the app is used | 23 | 834 |
| *WLASL* (`risangbaskoro/wlasl-processed`) | Older web videos, many signers | 23 | 185 (EMERGENCY's 4 were too few) |

All 4,400 converted samples (numbers only, no video) are in `training/data/signbridge_training_data.zip`,
so the model can be retrained without downloading anything.

Signs: HELLO, GOODBYE, YES, NO, PLEASE, THANK-YOU, SORRY, HELP, PAIN, DOCTOR, NURSE, MEDICINE, HOSPITAL,
WATER, MONEY, BANK, UNDERSTAND, NAME, WHERE, WHAT, SICK, TODAY, WAIT. ASL Citizen has two ways to sign
DOCTOR, HOSPITAL, MONEY and WHAT; both are trained under the same word.

## How good is it

Measured the honest way: a model was trained **without 15 people** and tested on their 1,000
recordings, so it had never seen those signers.

| Test (people the model never saw) | Samples | Accuracy |
|---|---|---|
| **All held-out people** | 1,000 | **89.0 %** |
| Webcam signers only (ASL Citizen's own test signers) | 342 | 88.0 % |
| Phone-video signers only | 658 | 89.5 % |
| Answers with confidence ≥ 75 % (the app's default threshold; 93 % of answers) | 930 | 91.8 % |
| Final model, random 15 % test split (people also seen in training, so optimistic; the app shows this figure) | 659 | 88.8 % |

Per sign on the held-out **webcam** signers (recall):
1.00 BANK, GOODBYE, HELLO, PAIN, PLEASE, SICK, SORRY, WAIT, WATER, YES ·
0.93 UNDERSTAND · 0.92 MONEY, WHERE · 0.91 NO, TODAY · 0.89 HOSPITAL · 0.86 NAME · 0.85 HELP ·
0.83 THANK-YOU · 0.72 DOCTOR · 0.67 NURSE · 0.62 MEDICINE · **0.60 WHAT**.

Weakest: WHAT (two different signs, confused with WAIT), MEDICINE and NURSE (confused with MONEY and
each other), DOCTOR (confused with MONEY). Only ~12–25 test samples per sign, so each per-sign figure
can be off by ±10 points.

Limits to state in a report: isolated signs only (no sentences); the data is from fluent Deaf
signers, so learners who sign less precisely will score lower; live accuracy with your webcam has not
been measured yet (see `docs/TEST_CHECKLIST.md`).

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
signers) and `--balance` (signs with ~30 samples count as much as signs with ~370).

## Retrain or add signs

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
