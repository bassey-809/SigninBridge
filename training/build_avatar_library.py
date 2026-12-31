"""Stage 1 of building the avatar's built-in sign motion library from the training recordings.

For each sign the model knows, rank the clean recordings from most to least typical, so the avatar
(2D and 3D) can perform the sign. Stage 2 (frontend/scripts/build-avatar-library.ts) checks the top
candidates with the recognition model and keeps the most typical one it recognises. The recordings are landmark numbers from real signers
(Kaggle Google ASL Signs, ASL Citizen, WLASL), never video.

Steps per sign:
  1. Load every recording of the sign from the training-data zip.
  2. Make each one right-hand dominant (mirror left-handed recordings), because the avatar signs
     right-handed and averaging the two sides would mix different movements.
  3. Keep recordings where the dominant hand is tracked in most frames and the body in all of them.
  4. Fill short tracking gaps in each hand by interpolation; drop a hand tracked in too few frames.
  5. If at least 40% of recordings show both hands, the sign is two-handed: keep only those.
  6. Rank by typicality: total distance to all the others (the first is the medoid). This pushes
     mislabelled or unusual recordings to the end.
  7. Lightly smooth over time to remove tracking jitter.

Output: artifacts/avatar_candidates.json  {GLOSS: [[[180] x 30], ...]}, most typical first.

    python build_avatar_library.py                      # uses data/signbridge_training_data.zip
    python build_avatar_library.py --zip path/to/folder # or a folder of converted recordings
    cd ../frontend && npx vite-node scripts/build-avatar-library.ts
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "data" / "signbridge_training_data.zip"
LABELS = ROOT.parent / "frontend" / "public" / "models" / "signbridge" / "labels.json"
OUT = ROOT / "artifacts" / "avatar_candidates.json"

# Feature layout (must match frontend/src/config.ts): pose 7 pts | left hand 21 | right hand 21 | face 11, each x,y,z.
POSE, LEFT, RIGHT, FACE = slice(0, 21), slice(21, 84), slice(84, 147), slice(147, 180)
# Mirror pairs. Pose order: nose, L shoulder, R shoulder, L elbow, R elbow, L wrist, R wrist.
POSE_SWAP = [0, 2, 1, 4, 3, 6, 5]
# Face order: 1 nose, 13/14 lips (centre), 61/291 mouth corners, 33/263 eye corners, 70/300 and 105/334 brows.
FACE_SWAP = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]

MIN_DOMINANT = 0.6      # dominant hand tracked in at least 60% of frames
MIN_SECOND = 0.35       # the other hand is kept only if tracked in at least 35% of frames
TWO_HANDED_SHARE = 0.4  # a sign counts as two-handed if at least 40% of usable recordings show both hands


def present(block: np.ndarray) -> np.ndarray:
    """Per-frame flag: is this block tracked (not all zeros)?"""
    return np.abs(block).sum(axis=1) > 0


def mirror(seq: np.ndarray) -> np.ndarray:
    """Left-right mirror: negate x, swap left/right body points and hands."""
    out = seq.copy()
    pose = seq[:, POSE].reshape(-1, 7, 3)[:, POSE_SWAP]
    face = seq[:, FACE].reshape(-1, 11, 3)[:, FACE_SWAP]
    out[:, POSE] = pose.reshape(-1, 21)
    out[:, FACE] = face.reshape(-1, 33)
    out[:, LEFT], out[:, RIGHT] = seq[:, RIGHT], seq[:, LEFT]
    xs = np.arange(0, 180, 3)
    tracked = out[:, xs] != 0
    out[:, xs] = np.where(tracked, -out[:, xs], 0.0)
    return out


def fill_gaps(seq: np.ndarray, block: slice) -> bool:
    """Interpolate missing frames of a hand in place. Returns False if the hand is never tracked."""
    ok = present(seq[:, block])
    if not ok.any():
        return False
    t = np.arange(len(seq))
    cols = seq[:, block]
    for c in range(cols.shape[1]):
        cols[:, c] = np.interp(t, t[ok], cols[ok, c])   # holds the first/last value at the ends
    seq[:, block] = cols
    return True


def smooth(seq: np.ndarray) -> np.ndarray:
    """Centred 3-frame moving average (ends kept), applied only where data exists."""
    out = seq.copy()
    out[1:-1] = (seq[:-2] + seq[1:-1] + seq[2:]) / 3
    out[seq == 0] = 0
    return out


def prepare(frames: list) -> np.ndarray | None:
    """Clean one recording, or None if it is not usable."""
    seq = np.asarray(frames, dtype=np.float64)
    if seq.shape != (30, 180) or not np.isfinite(seq).all():
        return None
    if not present(seq[:, POSE]).all():
        return None
    left, right = present(seq[:, LEFT]).mean(), present(seq[:, RIGHT]).mean()
    if left > right:
        seq = mirror(seq)
        left, right = right, left
    if right < MIN_DOMINANT:
        return None
    fill_gaps(seq, RIGHT)
    if left >= MIN_SECOND:
        fill_gaps(seq, LEFT)
    else:
        seq[:, LEFT] = 0
    return seq


def descriptor(seq: np.ndarray) -> np.ndarray:
    """What two recordings are compared on: arm and hand positions (x, y only: depth is noisy) and
    hand shape relative to the wrist."""
    pose = seq[:, POSE].reshape(30, 7, 3)[:, 1:, :2]
    hand = seq[:, RIGHT].reshape(30, 21, 3)[:, :, :2]
    shape = hand - hand[:, :1]
    other = seq[:, LEFT].reshape(30, 21, 3)[:, 0, :2]      # wrist of the second hand (0 if absent)
    return np.concatenate([pose.ravel(), hand[:, 0].ravel(), 2.0 * shape.ravel(), other.ravel()])


def rank_by_typicality(cands: list[np.ndarray]) -> list[int]:
    d = np.stack([descriptor(c) for c in cands])
    dist = np.sqrt(((d[:, None, :] - d[None, :, :]) ** 2).sum(-1))
    return [int(i) for i in np.argsort(dist.sum(1))]


def build(zip_path: Path, labels: list[str], max_cands: int, keep: int, seed: int) -> tuple[dict, dict]:
    by_label: dict[str, list] = {g: [] for g in labels}
    seen: dict[str, int] = {g: 0 for g in labels}
    cap = 2 * max_cands                         # keep memory bounded on big datasets: a random sample per sign
    pick = np.random.default_rng(seed + 1)

    def add(rec: dict) -> None:
        g = rec.get("label")
        if g not in by_label:
            return
        frames = np.asarray(rec["frames"], dtype=np.float32)
        seen[g] += 1
        if len(by_label[g]) < cap:
            by_label[g].append(frames)
        else:                                   # reservoir sampling: every recording equally likely to be kept
            j = int(pick.integers(seen[g]))
            if j < cap:
                by_label[g][j] = frames

    if zip_path.is_dir():                       # a folder of converted recordings (searched recursively)
        for f in sorted(zip_path.rglob("*.json")):
            add(json.loads(f.read_text()))
    else:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    add(json.loads(z.read(name)))
    rng = np.random.default_rng(seed)
    signs, report = {}, {}
    for gloss in labels:
        cands = [c for c in (prepare(f) for f in by_label[gloss]) if c is not None]
        report[gloss] = {"recordings": seen[gloss], "usable": len(cands)}
        if not cands:
            continue
        # If many recordings show the second hand, the sign uses both hands: compare only those, so the
        # (often poorly tracked) second hand is not lost to the one-handed majority.
        two = [c for c in cands if present(c[:, LEFT]).any()]
        if len(two) >= TWO_HANDED_SHARE * len(cands):
            cands = two
        if len(cands) > max_cands:
            cands = [cands[i] for i in rng.choice(len(cands), max_cands, replace=False)]
        ranked = [smooth(cands[i]) for i in rank_by_typicality(cands)[:keep]]
        report[gloss]["two_handed"] = bool(present(ranked[0][:, LEFT]).any())
        signs[gloss] = [np.round(c, 3).tolist() for c in ranked]
    return signs, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="training-data zip, or a folder of recordings")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-candidates", type=int, default=120)
    ap.add_argument("--keep", type=int, default=10, help="candidates kept per sign for stage 2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", type=Path, default=LABELS, help="labels.json listing the signs to build")
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text())["labels"]
    signs, report = build(args.zip, labels, args.max_candidates, args.keep, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(signs, separators=(",", ":")))
    for g, r in report.items():
        print(f"{g:12s} {r['usable']:4d}/{r['recordings']:<4d} usable  {'two hands' if r.get('two_handed') else ''}")
    print(f"{len(signs)}/{len(labels)} signs -> {args.out} ({args.out.stat().st_size // 1024} KB)")
    print("Next: cd ../frontend && npx vite-node scripts/build-avatar-library.ts")


if __name__ == "__main__":
    main()
