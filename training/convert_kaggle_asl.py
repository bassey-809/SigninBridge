"""Convert Google's public "Isolated Sign Language Recognition" (Kaggle: asl-signs) landmark files
into SignBridge training samples.

The Kaggle data was recorded with MediaPipe Holistic (468 face, 33 pose, 21+21 hand points per frame),
which uses the same point numbering as the three MediaPipe landmarkers the app runs in the browser.
This script reproduces frontend/src/lib/features.ts exactly (extractFeatures, trimToActive,
resampleNearest), so converted samples look like samples recorded with the Collect page.

Only signs that exist in the app's vocabulary are converted (see LABEL_MAP).

Usage (Python 3.10+, needs pandas + pyarrow):
    kaggle competitions download -c asl-signs -f train.csv            # plus the parquet files you need
    python convert_kaggle_asl.py --kaggle-dir /path/to/asl-signs --out /path/to/converted
    python train.py --data /path/to/converted --mirror

Data licence: see the competition's data page on Kaggle. The converted samples are not committed to git.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from config import FEATURE_DIM, SEQ_LEN

# Kaggle sign name -> SignBridge gloss (only signs in frontend/src/config.ts STARTER_VOCAB).
LABEL_MAP = {
    "hello": "HELLO", "bye": "GOODBYE", "yes": "YES", "no": "NO", "please": "PLEASE",
    "thankyou": "THANK-YOU", "water": "WATER", "where": "WHERE", "sick": "SICK", "wait": "WAIT",
}

# Must match frontend/src/config.ts
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]
FACE_IDX = [1, 13, 14, 61, 291, 33, 263, 70, 300, 105, 334]
HAND_POINTS = 21
ACTIVE_WRIST_Y_MAX = 1.6
MIN_SIGN_FRAMES = 6
MIN_SHOULDER_SCALE = 0.05

# The Kaggle files do not store the video size. Hand bone lengths are constant in reality, so the
# width/height ratio that makes them most consistent across frames was estimated per participant:
# all 21 participants fell between 0.76 and 0.88 (portrait phone video). 0.82 is used for everyone.
DEFAULT_ASPECT = 0.82


def extract_features(pose, left, right, face, aspect: float):
    """Python port of extractFeatures(). Arrays are (n,3) or None. Returns (180 floats, active) or None."""
    if pose is None:
        return None
    ls, rs = pose[11], pose[12]
    o = (ls + rs) / 2
    scale = math.hypot((ls[0] - rs[0]) * aspect, ls[1] - rs[1])
    if not scale > MIN_SHOULDER_SCALE:
        return None

    out: list[float] = []

    def push(p, z_rel):
        out.extend([((p[0] - o[0]) * aspect) / scale, (p[1] - o[1]) / scale, (z_rel * aspect) / scale])

    for i in POSE_IDX:
        push(pose[i], pose[i][2] - o[2])

    l_hand, r_hand = assign_hands([h for h in (left, right) if h is not None], pose[15], pose[16], aspect)
    active = False
    for hand in (l_hand, r_hand):
        if hand is None:
            out.extend([0.0] * HAND_POINTS * 3)
            continue
        for p in hand:
            push(p, p[2])  # hand z is already relative to the wrist
        if (hand[0][1] - o[1]) / scale < ACTIVE_WRIST_Y_MAX:
            active = True

    if face is not None:
        for i in FACE_IDX:
            push(face[i], face[i][2] - o[2])
    else:
        out.extend([0.0] * len(FACE_IDX) * 3)

    assert len(out) == FEATURE_DIM
    return out, active


def assign_hands(hands, left_wrist, right_wrist, aspect):
    """Python port of assignHands(): give each hand to the nearest pose wrist."""
    if not hands:
        return None, None

    def dist(h, w):
        return math.hypot((h[0][0] - w[0]) * aspect, h[0][1] - w[1])

    if len(hands) == 1:
        h = hands[0]
        return (h, None) if dist(h, left_wrist) <= dist(h, right_wrist) else (None, h)
    a, b = hands[0], hands[1]
    straight = dist(a, left_wrist) + dist(b, right_wrist)
    swapped = dist(b, left_wrist) + dist(a, right_wrist)
    return (a, b) if straight <= swapped else (b, a)


def frames_to_sequence(frames):
    """Port of framesToSequence(): trim to the frames with raised hands, resample to SEQ_LEN."""
    idx = [i for i, (_, active) in enumerate(frames) if active]
    if not idx:
        return None
    trimmed = [f for f, _ in frames[idx[0]: idx[-1] + 1]]
    if len(trimmed) < MIN_SIGN_FRAMES:
        return None
    n = len(trimmed)
    # JavaScript Math.round rounds .5 up; Python round() rounds to even, so use floor(x + 0.5).
    return [list(trimmed[math.floor(i * (n - 1) / (SEQ_LEN - 1) + 0.5)]) for i in range(SEQ_LEN)]


def _part(df_frame, kind, n):
    part = df_frame.get(kind)
    if part is None:
        return None
    arr = part
    if arr.shape[0] != n or np.isnan(arr).any():
        return None
    return arr


def convert_file(path: Path, aspect: float):
    import pandas as pd

    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = []
    for _, fdf in df.groupby("frame", sort=True):
        parts = {}
        for kind, kdf in fdf.groupby("type"):
            parts[kind] = kdf.sort_values("landmark_index")[["x", "y", "z"]].to_numpy(dtype=np.float64)
        pose = _part(parts, "pose", 33)
        feat = extract_features(pose, _part(parts, "left_hand", HAND_POINTS), _part(parts, "right_hand", HAND_POINTS),
                                _part(parts, "face", 468), aspect)
        # A frame without a body counts as "hands down", like EMPTY_FRAME in the browser.
        frames.append(feat if feat is not None else ([0.0] * FEATURE_DIM, False))
    return frames_to_sequence(frames)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaggle-dir", required=True, help="folder with train.csv and train_landmark_files/")
    p.add_argument("--out", required=True, help="output folder (one JSON per sample, grouped by sign)")
    p.add_argument("--aspect", type=float, default=DEFAULT_ASPECT, help="video width / height")
    p.add_argument("--holdout", default="", help="comma-separated participant ids to write to <out>_holdout instead")
    args = p.parse_args()

    root = Path(args.kaggle_dir)
    out = Path(args.out)
    holdout = {s for s in args.holdout.split(",") if s}
    hold_out = out.parent / (out.name + "_holdout")
    stats: Counter = Counter()
    with open(root / "train.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["sign"] in LABEL_MAP]
    for r in rows:
        src = root / r["path"]
        if not src.exists():
            stats["missing file"] += 1
            continue
        seq = convert_file(src, args.aspect)
        if seq is None:
            stats["no raised hands / too short"] += 1
            continue
        label = LABEL_MAP[r["sign"]]
        dest_root = hold_out if r["participant_id"] in holdout else out
        dest = dest_root / label / f"kaggle-{r['sequence_id']}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        rec = {"label": label, "frames": [[round(v, 5) for v in f] for f in seq],
               "signer": f"kaggle-{r['participant_id']}", "session": "kaggle-asl-signs", "language": "ASL"}
        dest.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        stats["converted"] += 1
        stats[f"label {label}"] += 1
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
