"""Turn sign videos (e.g. the public ASL Citizen or WLASL datasets) into SignBridge training samples.

Runs the same three MediaPipe landmarkers as the browser (frontend/src/lib/vision.ts: hand x2, pose
lite, face every 3rd frame) and the same feature code (ported in convert_kaggle_asl.py), so a sample
from a video looks like a sample recorded with the Collect page.

Input: a CSV with columns  video,label,signer   (video = path to an .mp4; label = SignBridge gloss).
Output: <out>/<LABEL>/<name>.json, one sample per video. Videos whose hands never reach signing height
are skipped, exactly as the app would skip them.

Usage (Python 3.10/3.11):
    pip install mediapipe==0.10.15 opencv-python-headless pandas
    # model files: the same URLs as MEDIAPIPE in frontend/src/config.ts
    python extract_video_landmarks.py --list videos.csv --models path/to/task_files --out path/to/samples
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from convert_kaggle_asl import extract_features, frames_to_sequence
from config import FEATURE_DIM

FACE_EVERY = 3  # MEDIAPIPE.faceEvery in frontend/src/config.ts

_engine = None


def _init(models_dir: str) -> None:
    global _engine
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    def opts(cls, name, **kw):
        return cls(base_options=BaseOptions(model_asset_path=os.path.join(models_dir, name)),
                   running_mode=vision.RunningMode.VIDEO, **kw)

    _engine = {
        "mp": mp,
        "hand": vision.HandLandmarker.create_from_options(opts(vision.HandLandmarkerOptions, "hand_landmarker.task", num_hands=2)),
        "pose": vision.PoseLandmarker.create_from_options(opts(vision.PoseLandmarkerOptions, "pose_landmarker_lite.task", num_poses=1)),
        "face": vision.FaceLandmarker.create_from_options(opts(vision.FaceLandmarkerOptions, "face_landmarker.task", num_faces=1)),
        "ts": 0,
    }


def _arr(landmarks) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float64)


def video_to_sequence(path: str):
    import cv2

    e = _engine
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    last_face = None
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        img = e["mp"].Image(image_format=e["mp"].ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        # Timestamps must strictly increase across videos too (one landmarker instance per process).
        e["ts"] += max(1, int(round(1000 / fps)))
        hands = e["hand"].detect_for_video(img, e["ts"]).hand_landmarks
        pose = e["pose"].detect_for_video(img, e["ts"]).pose_landmarks
        if i % FACE_EVERY == 0:
            face = e["face"].detect_for_video(img, e["ts"]).face_landmarks
            last_face = _arr(face[0]) if face else None
        i += 1
        hand_arrs = [_arr(hl) for hl in hands]
        feat = extract_features(_arr(pose[0]) if pose else None,
                                hand_arrs[0] if len(hand_arrs) > 0 else None,
                                hand_arrs[1] if len(hand_arrs) > 1 else None,
                                last_face, w / h)
        frames.append(feat if feat is not None else ([0.0] * FEATURE_DIM, False))
    cap.release()
    return frames_to_sequence(frames)


def _work(job):
    video, label, signer, out = job
    dest = Path(out) / label / (Path(video).stem + ".json")
    if dest.exists():
        return label, "exists"
    try:
        seq = video_to_sequence(video)
    except Exception as exc:  # a broken video should not stop the batch
        return label, f"error {type(exc).__name__}"
    if seq is None:
        return label, "no raised hands / too short"
    dest.parent.mkdir(parents=True, exist_ok=True)
    rec = {"label": label, "frames": [[round(v, 5) for v in f] for f in seq],
           "signer": signer, "session": Path(out).name, "language": "ASL"}
    dest.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    return label, "converted"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", required=True, help="CSV with columns video,label,signer")
    p.add_argument("--models", required=True, help="folder with hand_landmarker.task, pose_landmarker_lite.task, face_landmarker.task")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    with open(args.list, newline="") as fh:
        jobs = [(r["video"], r["label"], r["signer"], args.out) for r in csv.DictReader(fh)]
    stats: dict[str, int] = {}
    with Pool(args.workers, initializer=_init, initargs=(args.models,)) as pool:
        for n, (label, status) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4), 1):
            stats[status] = stats.get(status, 0) + 1
            if status == "converted":
                stats[f"label {label}"] = stats.get(f"label {label}", 0) + 1
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
