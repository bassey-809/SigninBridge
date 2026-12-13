"""Add signs to SignBridge from the public ASL Citizen dataset on Kaggle (2,731 ASL signs, ~30 webcam
videos each, 52 Deaf signers). Downloads ONLY the videos of the signs you ask for (not the 46 GB),
turns them into training samples, and you then retrain.

One-time setup (Python 3.10/3.11):
    pip install kaggle remotezip pandas mediapipe==0.10.15 opencv-python-headless "numpy<2"
    Kaggle token: kaggle.com > Settings > API Tokens > Generate, then save it to ~/.kaggle/access_token

Find the dataset's name for a word (variants such as DOCTOR1 / DOCTOR2 are different ways to sign it):
    python add_kaggle_signs.py --search coffee doctor
Add signs (each "DATASET_NAME=GLOSS"; a bare name keeps its own name; variants of one word may share a gloss):
    python add_kaggle_signs.py --signs DOCTOR1=DOCTOR DOCTOR2=DOCTOR COFFEE --out data/asl_citizen
Then retrain on everything (unzip data/signbridge_training_data.zip into data/ first):
    python train.py --data data --mirror --balance

Also add each new gloss to STARTER_VOCAB in frontend/src/config.ts with its English text, so the app
shows "coffee" instead of "COFFEE". Data licence: ASL Citizen is for research and education; see its
Kaggle page.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = ("abd0kamel", "asl-citizen")
SPLITS = [f"ASL_Citizen/splits/{s}.csv" for s in ("train", "val", "test")]
MODEL_URLS = {  # same files as MEDIAPIPE in frontend/src/config.ts
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def archive_url() -> str:
    """One Kaggle API call: a signed link to the dataset archive, which is then read by byte ranges."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        r = ApiDownloadDatasetRequest()
        r.owner_slug, r.dataset_slug = DATASET
        return k.datasets.dataset_api_client.download_dataset(r).url


def read_index(z) -> list[dict]:
    rows = []
    for name in SPLITS:
        rows += list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search", nargs="+", help="show dataset sign names containing these words")
    p.add_argument("--signs", nargs="+", help="DATASET_NAME or DATASET_NAME=GLOSS")
    p.add_argument("--out", default=str(HERE / "data" / "asl_citizen"), help="where samples are written")
    p.add_argument("--work", default=str(HERE / "kaggle_cache"), help="downloaded videos and model files")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()
    if not args.search and not args.signs:
        p.error("give --search or --signs")

    from remotezip import RemoteZip

    z = RemoteZip(archive_url())
    index = read_index(z)
    names = sorted({r["Gloss"] for r in index})

    if args.search:
        for word in args.search:
            hits = [n for n in names if word.upper() in n]
            print(f"{word}: " + (", ".join(f"{h} ({sum(r['Gloss'] == h for r in index)} videos)" for h in hits) or "not found"))
        return 0

    mapping = {}
    for s in args.signs:
        src, _, gloss = s.partition("=")
        src, gloss = src.upper(), (gloss or s).upper()
        if src not in names:
            print(f"'{src}' is not in the dataset. Use --search to find its name.")
            return 1
        mapping[src] = gloss

    work = Path(args.work)
    models = work / "models"
    models.mkdir(parents=True, exist_ok=True)
    for fname, url in MODEL_URLS.items():
        if not (models / fname).exists():
            print(f"downloading {fname}")
            urllib.request.urlretrieve(url, models / fname)

    jobs = [r for r in index if r["Gloss"] in mapping]
    print(f"downloading {len(jobs)} videos for {len(set(mapping.values()))} sign(s)")
    for i, r in enumerate(jobs, 1):
        member = f"ASL_Citizen/videos/{r['Video file']}"
        if not (work / member).exists():
            z.extract(member, work)
        if i % 25 == 0:
            print(f"  {i}/{len(jobs)}")

    list_csv = work / "videos.csv"
    with open(list_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "label", "signer"])
        for r in jobs:
            w.writerow([work / f"ASL_Citizen/videos/{r['Video file']}", mapping[r["Gloss"]], f"citizen-{r['Participant ID']}"])

    print("extracting landmarks (same detectors and features as the browser)")
    return subprocess.call([sys.executable, str(HERE / "extract_video_landmarks.py"), "--list", str(list_csv),
                            "--models", str(models), "--out", args.out, "--workers", str(args.workers)])


if __name__ == "__main__":
    raise SystemExit(main())
