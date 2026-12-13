"""Dataset loading, splitting, augmentation and metrics. NumPy only (no TensorFlow needed),
so it can be unit-tested anywhere.

Input files are the JSON samples saved by the backend (backend/data/dataset/<LABEL>/<id>.json)
or the "samples" JSON exported from the Collect page. Each sample looks like:
    {"label": "PAIN", "frames": [[180 numbers] x 30], "signer": "...", "session": "..."}
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from config import FEATURE_DIM, SEQ_LEN


def _iter_records(obj) -> Iterator[dict]:
    if isinstance(obj, list):
        for item in obj:
            yield from _iter_records(item)
    elif isinstance(obj, dict):
        if "frames" in obj and "label" in obj:
            yield obj
        elif "samples" in obj:
            yield from _iter_records(obj["samples"])


def load_samples(path: str | Path) -> tuple[np.ndarray, list[str], dict]:
    """Return (X[N,SEQ_LEN,FEATURE_DIM], labels, report). Bad samples are skipped and counted."""
    path = Path(path)
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    X: list[np.ndarray] = []
    y: list[str] = []
    skipped: Counter = Counter()
    for f in files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped["unreadable file"] += 1
            continue
        for rec in _iter_records(obj):
            label = rec.get("label")
            if not isinstance(label, str) or not label.strip():
                skipped["bad label"] += 1
                continue
            try:
                arr = np.asarray(rec["frames"], dtype=np.float32)
            except (ValueError, TypeError):
                skipped["not numeric"] += 1
                continue
            if arr.shape != (SEQ_LEN, FEATURE_DIM):
                skipped["wrong shape"] += 1
                continue
            if not np.isfinite(arr).all():
                skipped["NaN/inf"] += 1
                continue
            X.append(arr)
            y.append(label.strip())
    Xa = np.stack(X) if X else np.zeros((0, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    return Xa, y, {"files": len(files), "loaded": len(y), "skipped": dict(skipped)}


def filter_labels(X: np.ndarray, y: list[str], *, exclude_prefixes: Iterable[str] = (), min_samples: int = 1):
    """Drop labels with a forbidden prefix (e.g. FS- fingerspelling) or too few samples.
    Returns (X, y, dropped) where dropped maps label -> reason."""
    counts = Counter(y)
    dropped: dict[str, str] = {}
    keep_labels = set()
    for label, n in counts.items():
        if any(label.startswith(p) for p in exclude_prefixes):
            dropped[label] = "excluded prefix"
        elif n < min_samples:
            dropped[label] = f"only {n} samples (need {min_samples})"
        else:
            keep_labels.add(label)
    idx = [i for i, lab in enumerate(y) if lab in keep_labels]
    return X[idx], [y[i] for i in idx], dropped


def stratified_split(y: list[str], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42):
    """Per-class shuffle split. Classes with fewer than 5 samples go entirely to training."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(y)
    tr: list[int] = []
    va: list[int] = []
    te: list[int] = []
    for label in sorted(set(y)):
        idx = np.flatnonzero(arr == label)
        rng.shuffle(idx)
        n = len(idx)
        n_te = max(1, round(n * test_frac)) if n >= 5 else 0
        n_va = max(1, round(n * val_frac)) if n >= 5 else 0
        te.extend(idx[:n_te].tolist())
        va.extend(idx[n_te:n_te + n_va].tolist())
        tr.extend(idx[n_te + n_va:].tolist())
    return np.array(tr, dtype=int), np.array(va, dtype=int), np.array(te, dtype=int)


# Point order inside one frame (see frontend/src/config.ts): pose 7 | left hand 21 | right hand 21 | face 11.
# MIRROR_PERM[i] = the point that lands at position i when the body is flipped left <-> right.
_POSE_MIRROR = [0, 2, 1, 4, 3, 6, 5]                      # nose, shoulders, elbows, wrists
_FACE_MIRROR = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]         # nose, lips, mouth corners, eyes, eyebrows
MIRROR_PERM = np.array(
    _POSE_MIRROR
    + [7 + 21 + k for k in range(21)]                     # left-hand slot takes the right hand
    + [7 + k for k in range(21)]                          # right-hand slot takes the left hand
    + [49 + k for k in _FACE_MIRROR]
)


def mirror(X: np.ndarray) -> np.ndarray:
    """Flip signs left <-> right (as if signed with the other dominant hand)."""
    n, t, d = X.shape
    pts = X.reshape(n, t, d // 3, 3)[:, :, MIRROR_PERM].copy()
    pts[..., 0] *= -1.0
    return pts.reshape(n, t, d)


def augment(X: np.ndarray, rng: np.random.Generator, *, scale: float = 0.10, rot: float = 0.15,
            shift: float = 0.05, noise: float = 0.01, max_roll: int = 2, mirror_prob: float = 0.0) -> np.ndarray:
    """Random scale, in-plane rotation, shift, noise and small time shift, and (optionally) a
    left/right mirror with probability mirror_prob. Missing body parts are exact zeros and stay zero."""
    n, t, d = X.shape
    X = X.astype(np.float32).copy()
    if mirror_prob > 0:
        flip = rng.random(n) < mirror_prob
        if flip.any():
            X[flip] = mirror(X[flip])
    pts = X.reshape(n, t, d // 3, 3)
    present = (np.abs(pts).sum(axis=-1) > 1e-8)[..., None]

    pts *= rng.uniform(1 - scale, 1 + scale, (n, 1, 1, 1)).astype(np.float32)

    theta = rng.uniform(-rot, rot, n).astype(np.float32)
    c = np.cos(theta)[:, None, None]
    s = np.sin(theta)[:, None, None]
    x, y = pts[..., 0].copy(), pts[..., 1].copy()
    pts[..., 0] = c * x - s * y
    pts[..., 1] = s * x + c * y

    offset = rng.uniform(-shift, shift, (n, 1, 1, 3)).astype(np.float32)
    offset[..., 2] = 0.0
    pts += offset
    pts += rng.normal(0.0, noise, pts.shape).astype(np.float32)
    pts = np.where(present, pts, 0.0).astype(np.float32)

    if max_roll > 0:
        for i in range(n):
            k = int(rng.integers(-max_roll, max_roll + 1))
            if k == 0:
                continue
            rolled = np.roll(pts[i], k, axis=0)
            if k > 0:
                rolled[:k] = pts[i, 0]
            else:
                rolled[k:] = pts[i, -1]
            pts[i] = rolled
    return pts.reshape(n, t, d)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for a, b in zip(y_true, y_pred):
        cm[int(a), int(b)] += 1
    return cm


def per_class_report(cm: np.ndarray, labels: list[str]) -> dict:
    out = {}
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        out[label] = {
            "precision": (tp / predicted) if predicted else None,
            "recall": (tp / support) if support else None,
            "support": support,
        }
    return out
