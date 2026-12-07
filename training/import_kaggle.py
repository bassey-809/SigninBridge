"""Convert the Kaggle "Google - Isolated Sign Language Recognition" (asl-signs) dataset into
training data for SignBridge.

The dataset holds MediaPipe landmarks (not video) for ~94,000 clips of 250 ASL signs by 21 Deaf
signers. Each clip is turned into the same 30 x 180 numbers the app computes from the webcam
(see kaggle_features.py), so a model trained on it works in the browser.

Download (needs a free Kaggle account; first open the competition page, press "Join" / accept the
rules, then):
    pip install kaggle            # put your kaggle.json API token in %USERPROFILE%\\.kaggle\\
    kaggle competitions download -c asl-signs      # ~40 GB zip; you do NOT need to unzip it

Use (from the training/ folder):
    python import_kaggle.py --source path\\to\\asl-signs.zip
    python import_kaggle.py --source asl-signs.zip --list-signs          # show all 250 Kaggle signs
    python import_kaggle.py --source asl-signs.zip --signs hello,yes,no  # pick your own
    python import_kaggle.py --source asl-signs.zip --signs all           # all 250 (big, slow)
Then train:
    python train.py --data kaggle_asl.npz --mirror --split-by-signer --aug-factor 1
    python train.py --data kaggle_asl.npz ../backend/data/dataset --mirror --split-by-signer --aug-factor 1
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from kaggle_features import extract_features, frames_to_sequence

HERE = Path(__file__).resolve().parent

# Kaggle sign name -> SignBridge gloss. The first group matches the app's starter vocabulary;
# the rest are useful in a hospital or bank. The Kaggle vocabulary comes from a children's word
# list, so DOCTOR, NURSE, MEDICINE, HOSPITAL, MONEY, BANK, ACCOUNT, HELP and EMERGENCY are NOT in it:
# record those yourself with the Collect page.
DEFAULT_SIGNS: dict[str, str] = {
    # starter vocabulary
    "hello": "HELLO", "bye": "GOODBYE", "yes": "YES", "no": "NO", "please": "PLEASE",
    "thankyou": "THANK-YOU", "sick": "SICK", "water": "WATER", "wait": "WAIT", "where": "WHERE",
    "owie": "PAIN",  # Kaggle's "owie" is the ASL sign HURT / PAIN
    # needs and feelings
    "hungry": "HUNGRY", "thirsty": "THIRSTY", "drink": "DRINK", "food": "FOOD", "fine": "FINE",
    "bad": "BAD", "sleep": "SLEEP", "sad": "SAD", "happy": "HAPPY",
    # time and questions
    "time": "TIME", "now": "NOW", "later": "LATER", "tomorrow": "TOMORROW", "yesterday": "YESTERDAY",
    "who": "WHO", "why": "WHY",
    # places, people, actions
    "home": "HOME", "police": "POLICE", "callonphone": "CALL", "mom": "MOM", "dad": "DAD",
    "finish": "FINISH",
    # body parts (pointing to where it hurts)
    "head": "HEAD", "ear": "EAR", "eye": "EYE", "mouth": "MOUTH", "nose": "NOSE", "tooth": "TOOTH",
    "arm": "ARM", "feet": "FEET", "hot": "HOT",
}

# The asl-signs videos are portrait phone selfies. MediaPipe divides x by the image width and y by
# the height, so the image shape matters. 3:4 portrait (0.75) is the best public estimate.
DEFAULT_ASPECT = 0.75

TYPES = {"pose": 33, "left_hand": 21, "right_hand": 21, "face": 468}
COLUMNS = ["frame", "type", "landmark_index", "x", "y", "z"]


# ---- Reading ----------------------------------------------------------------------------------
class Source:
    """The dataset as a .zip (read in place) or as an unzipped folder."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() else None
        if self.zip is None and not self.path.is_dir():
            raise SystemExit(f"ERROR: {path} is neither the asl-signs .zip nor its unzipped folder.")
        self.prefix = ""
        if self.zip is not None:  # the csv may sit inside a top folder
            names = [n for n in self.zip.namelist() if n.endswith("train.csv")]
            if not names:
                raise SystemExit("ERROR: train.csv not found in the zip. Is this the asl-signs download?")
            self.prefix = names[0][: -len("train.csv")]
        elif not (self.path / "train.csv").exists():
            raise SystemExit(f"ERROR: {self.path / 'train.csv'} not found.")

    def open(self, rel: str):
        if self.zip is not None:
            return io.BytesIO(self.zip.read(self.prefix + rel))
        return open(self.path / rel, "rb")

    def rows(self) -> list[dict]:
        with self.open("train.csv") as fh:
            return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))


def read_table(fileobj):
    """Read one landmark file -> dict of numpy columns. Kept separate so tests can replace it."""
    import pandas as pd  # imported here so the rest of the module works without pandas
    df = pd.read_parquet(fileobj, columns=COLUMNS)
    return {c: df[c].to_numpy() for c in COLUMNS}


# ---- Converting -------------------------------------------------------------------------------
def table_to_frames(t: dict) -> dict[str, np.ndarray]:
    """Long table (one row per landmark) -> {type: (n_frames, n_points, 3) with NaN for missing}."""
    frame = np.asarray(t["frame"])
    uniq = np.unique(frame)
    pos = np.searchsorted(uniq, frame)
    xyz = np.stack([np.asarray(t[c], dtype=np.float64) for c in ("x", "y", "z")], axis=1)
    kind = np.asarray(t["type"]).astype(str)
    idx = np.asarray(t["landmark_index"]).astype(np.int64)
    out = {}
    for name, n in TYPES.items():
        arr = np.full((len(uniq), n, 3), np.nan)
        m = (kind == name) & (idx >= 0) & (idx < n)
        arr[pos[m], idx[m]] = xyz[m]
        out[name] = arr
    return out


def _present(a: np.ndarray) -> bool:
    return bool(np.isfinite(a).all())


def convert_table(t: dict, aspect: float):
    """One clip -> (SEQ_LEN, FEATURE_DIM) float32, or a short reason string when it is unusable."""
    parts = table_to_frames(t)
    n = parts["pose"].shape[0]
    if n == 0:
        return "empty"
    frames = []
    for i in range(n):
        pose = parts["pose"][i]
        hands = [h for h in (parts["left_hand"][i], parts["right_hand"][i]) if _present(h)]
        face = parts["face"][i]
        r = extract_features(pose if _present(pose[[11, 12]]) else None, hands, face, aspect)
        frames.append(r if r is not None else (np.zeros(FEATURE_DIM), False))
    seq = frames_to_sequence(frames)
    if seq is None:
        return "too few frames with raised hands"
    if not np.isfinite(seq).all():
        return "NaN in features"
    return seq


_SRC: Source | None = None


def _init_worker(path: str):
    global _SRC
    _SRC = Source(path)


def _work(job):
    rel, aspect = job
    try:
        with _SRC.open(rel) as fh:
            table = read_table(fh)
    except Exception as e:  # noqa: BLE001 - report and continue
        return f"unreadable ({type(e).__name__})"
    return convert_table(table, aspect)


# ---- Main -------------------------------------------------------------------------------------
def gloss_for(sign: str) -> str:
    g = re.sub(r"[^A-Z0-9-]+", "-", sign.upper()).strip("-")
    return g[:40] or "SIGN"


def choose_signs(arg: str, available: set[str]) -> dict[str, str]:
    lower = {s.lower(): s for s in available}
    if arg == "default":
        chosen = {lower[k]: v for k, v in DEFAULT_SIGNS.items() if k in lower}
        missing = sorted(k for k in DEFAULT_SIGNS if k not in lower)
        if missing:
            print(f"Note: not found in this download: {', '.join(missing)}")
        return chosen
    if arg == "all":
        return {s: DEFAULT_SIGNS.get(s.lower(), gloss_for(s)) for s in available}
    chosen = {}
    for name in [x.strip() for x in arg.split(",") if x.strip()]:
        if name.lower() not in lower:
            raise SystemExit(f"ERROR: '{name}' is not a sign in the dataset. Use --list-signs to see them.")
        s = lower[name.lower()]
        chosen[s] = DEFAULT_SIGNS.get(s.lower(), gloss_for(s))
    return chosen


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="asl-signs .zip, or the folder you unzipped it into")
    p.add_argument("--out", default=str(HERE / "kaggle_asl.npz"))
    p.add_argument("--signs", default="default", help="'default', 'all', or a comma list of Kaggle sign names")
    p.add_argument("--max-per-sign", type=int, default=0, help="limit clips per sign (0 = all, ~380 each)")
    p.add_argument("--aspect", type=float, default=DEFAULT_ASPECT, help="video width / height (default 0.75)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list-signs", action="store_true", help="print the dataset's signs and exit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    src = Source(args.source)
    rows = src.rows()
    available = {r["sign"] for r in rows}
    if args.list_signs:
        counts = Counter(r["sign"] for r in rows)
        for s in sorted(available):
            mark = f"-> {DEFAULT_SIGNS[s.lower()]}" if s.lower() in DEFAULT_SIGNS else ""
            print(f"{s:16s} {counts[s]:5d} clips {mark}")
        return 0

    mapping = choose_signs(args.signs, available)
    if len(mapping) < 2:
        print("ERROR: choose at least 2 signs.")
        return 1
    by_sign = defaultdict(list)
    for r in rows:
        if r["sign"] in mapping:
            by_sign[r["sign"]].append(r)
    rng = np.random.default_rng(args.seed)
    jobs = []
    for s, rs in sorted(by_sign.items()):
        if args.max_per_sign and len(rs) > args.max_per_sign:
            rs = [rs[i] for i in sorted(rng.choice(len(rs), args.max_per_sign, replace=False))]
        jobs += rs
    print(f"{len(mapping)} signs, {len(jobs)} clips, aspect {args.aspect}, {args.workers} worker(s)")

    X, labels, signers, kaggle = [], [], [], []
    skipped: Counter = Counter()
    t0 = time.time()
    tasks = [(r["path"], args.aspect) for r in jobs]
    if args.workers > 1:
        pool = ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.source,))
        results = pool.map(_work, tasks, chunksize=32)
    else:
        _init_worker(args.source)
        results = map(_work, tasks)
    try:
        for i, (r, res) in enumerate(zip(jobs, results), 1):
            if isinstance(res, str):
                skipped[res] += 1
            else:
                X.append(res.astype(np.float16))
                labels.append(mapping[r["sign"]])
                signers.append(f"kaggle-{r['participant_id']}")
                kaggle.append(r["sign"])
            if i % 500 == 0 or i == len(jobs):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(jobs)} clips  ({rate:.0f}/s, about {(len(jobs) - i) / rate / 60:.1f} min left)")
    finally:
        if args.workers > 1:
            pool.shutdown()

    if not X:
        print(f"ERROR: no clip could be converted. Skipped: {dict(skipped)}")
        return 1
    out = Path(args.out)
    np.savez_compressed(out, X=np.stack(X), labels=np.array(labels), signers=np.array(signers),
                        kaggle_sign=np.array(kaggle), aspect=np.float32(args.aspect),
                        seq_len=np.int32(SEQ_LEN), feature_dim=np.int32(FEATURE_DIM))
    counts = Counter(labels)
    print(f"\nSaved {len(X)} sequences to {out} ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"Signers: {len(set(signers))}. Skipped: {dict(skipped) or 'none'}")
    print("Per sign: " + ", ".join(f"{g} {counts[g]}" for g in sorted(counts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
