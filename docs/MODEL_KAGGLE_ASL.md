# Starter model: 10 signs trained on public data

The model in `frontend/public/models/signbridge/` was trained on Google's public
**Isolated Sign Language Recognition** dataset (Kaggle competition `asl-signs`): MediaPipe landmark
recordings of ASL signs by 21 Deaf signers, filmed on phones. It is a starting point until you record
your own data; it is **not** trained on your camera, your lighting or your users.

## Signs it recognises

Only 10 of the 25 starter signs exist in that dataset (it was made for children's vocabulary):

| SignBridge gloss | Kaggle sign | samples used |
|---|---|---|
| HELLO | hello | 343 |
| GOODBYE | bye | 378 |
| YES | yes | 354 |
| NO | no | 307 |
| PLEASE | please | 361 |
| THANK-YOU | thankyou | 284 |
| WATER | water | 367 |
| WHERE | where | 337 |
| SICK | sick | 344 |
| WAIT | wait | 302 |

Not covered, so you still need to record them with the Collect page: SORRY, HELP, PAIN, DOCTOR, NURSE, MEDICINE, HOSPITAL, MONEY, BANK, ACCOUNT, UNDERSTAND, NAME, WHAT,
EMERGENCY, TODAY. After recording, retrain with both folders (see "Retrain" below); a sign the model
does not know is always classified as one of the 10 it does know, so expect the confirm card to appear.

## How good is it

Two measurements, both on recordings the model never trained on:

| Test | Samples | Accuracy |
|---|---|---|
| **New people**: trained on 17 signers, tested on the other 4 | 658 | **89.8 %** |
| Same, only answers with confidence ≥ 75 % (the app's default threshold; 91 % of answers) | 600 | 93.5 % |
| Same, answers below 75 % (the app asks for confirmation) | 58 | 51.7 % |
| Final model (all 21 signers), random 15 % test split; people also seen in training, so optimistic. This is the figure the app shows. | 507 | 92.1 % |

Per sign on new people (recall): WATER 0.99, SICK 0.97, PLEASE 0.94, WHERE 0.94, YES 0.93,
GOODBYE 0.91, WAIT 0.88, HELLO 0.81, THANK-YOU 0.79, NO 0.75.
Most common confusions: NO→WHERE, THANK-YOU↔WAIT, HELLO→SICK.

The "new people" figure is the honest one to quote. It is measured on phone video of fluent signers;
live webcam accuracy for your users is unknown until you test it (see `docs/TEST_CHECKLIST.md`).

## How the data was converted

`training/convert_kaggle_asl.py` repeats the browser's feature code (`extractFeatures`,
`trimToActive`, `resampleNearest` in `frontend/src/lib/features.ts`) in Python, so the samples look
like Collect-page recordings: 180 shoulder-relative numbers per frame, trimmed to the raised-hands
part, resampled to 30 frames. 394 of 3,771 recordings (10 %) were dropped because the hands never
reached signing height or the sign was shorter than 6 frames, exactly as the app would drop them.

The Kaggle files do not store the video size. The width/height ratio (0.82, portrait) was estimated
from the data: real hand bones have a fixed length, and that ratio makes them most consistent across
frames (all 21 signers gave 0.76–0.88).

Training used `--mirror` (half of the augmented copies are flipped left/right), so left- and
right-handed signing both work.

## Retrain

```bash
# 1. Accept the competition rules on kaggle.com/competitions/asl-signs, then download train.csv and
#    the parquet files you need (the whole competition is ~40 GB; only ~1.5 GB is needed for these signs).
# 2. Convert:
python convert_kaggle_asl.py --kaggle-dir path/to/asl-signs --out path/to/kaggle_converted
# 3. Train on public + your own recordings together (put both folders under one parent):
python train.py --data path/to/parent_folder --mirror
```

Data licence and terms: see the dataset page on Kaggle. The converted samples are not stored in git.
