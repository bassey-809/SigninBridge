"""Python copy of the browser's feature code (frontend/src/lib/features.ts).

It turns MediaPipe landmarks into the same 180 numbers per frame that the app computes live, so
data recorded elsewhere (for example the Kaggle "asl-signs" dataset) can train the app's model.

If you change features.ts or frontend/src/config.ts, change this file too.
tests/test_kaggle_features.py checks the two agree.
"""
from __future__ import annotations

import numpy as np

from config import FEATURE_DIM, SEQ_LEN

# Same values as frontend/src/config.ts
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]
FACE_IDX = [1, 13, 14, 61, 291, 33, 263, 70, 300, 105, 334]
HAND_POINTS = 21
ACTIVE_WRIST_Y_MAX = 1.6
MIN_SIGN_FRAMES = 6
MIN_SHOULDER_SCALE = 0.05

N_POSE = len(POSE_IDX) * 3          # 21
N_HAND = HAND_POINTS * 3            # 63
N_FACE = len(FACE_IDX) * 3          # 33
LEFT_START = N_POSE
RIGHT_START = N_POSE + N_HAND
FACE_START = N_POSE + 2 * N_HAND
assert FACE_START + N_FACE == FEATURE_DIM


def _finite(a) -> bool:
    return a is not None and np.isfinite(a).all()


def assign_hands(hands: list[np.ndarray], left_wrist: np.ndarray, right_wrist: np.ndarray, aspect: float):
    """Give each hand to the subject's left or right side by its distance to the pose wrists
    (same rule as assignHands in features.ts). Each hand is a (21, 3) array."""
    valid = [h for h in hands if h is not None and h.shape == (HAND_POINTS, 3) and _finite(h)]
    if not valid:
        return None, None

    def dist(h, w):
        return float(np.hypot((h[0, 0] - w[0]) * aspect, h[0, 1] - w[1]))

    if len(valid) == 1:
        h = valid[0]
        return (h, None) if dist(h, left_wrist) <= dist(h, right_wrist) else (None, h)
    a, b = valid[0], valid[1]
    straight = dist(a, left_wrist) + dist(b, right_wrist)
    swapped = dist(b, left_wrist) + dist(a, right_wrist)
    return (a, b) if straight <= swapped else (b, a)


def extract_features(pose, hands, face, aspect: float):
    """One frame -> (180 floats, hands_raised) or None when the shoulders are not found.

    pose: (33, 3) array or None; hands: list of (21, 3) arrays; face: (468+, 3) array or None.
    Coordinates are MediaPipe-normalised (x by image width, y by image height).
    aspect = image width / image height of the video the landmarks came from.
    """
    if pose is None or len(pose) < 17:
        return None
    ls, rs = pose[11], pose[12]
    if not (_finite(ls) and _finite(rs)):
        return None
    ox, oy, oz = (ls + rs) / 2.0
    scale = float(np.hypot((ls[0] - rs[0]) * aspect, ls[1] - rs[1]))
    if not scale > MIN_SHOULDER_SCALE:
        return None

    def block(points: np.ndarray, z_rel: np.ndarray) -> np.ndarray:
        out = np.empty((len(points), 3), dtype=np.float64)
        out[:, 0] = (points[:, 0] - ox) * aspect / scale
        out[:, 1] = (points[:, 1] - oy) / scale
        out[:, 2] = z_rel * aspect / scale
        return out.reshape(-1)

    f = np.zeros(FEATURE_DIM, dtype=np.float64)
    p = pose[POSE_IDX]
    if not _finite(p):
        return None
    f[:N_POSE] = block(p, p[:, 2] - oz)

    left, right = assign_hands(hands, pose[15], pose[16], aspect)
    active = False
    for start, hand in ((LEFT_START, left), (RIGHT_START, right)):
        if hand is None:
            continue
        f[start:start + N_HAND] = block(hand, hand[:, 2])  # hand z is already relative to the wrist
        if (hand[0, 1] - oy) / scale < ACTIVE_WRIST_Y_MAX:
            active = True

    if face is not None and len(face) > max(FACE_IDX):
        fp = face[FACE_IDX]
        if _finite(fp):
            f[FACE_START:] = block(fp, fp[:, 2] - oz)
    return f, active


def trim_to_active(frames: list[tuple[np.ndarray, bool]]):
    idx = [i for i, (_, active) in enumerate(frames) if active]
    return [] if not idx else frames[idx[0]:idx[-1] + 1]


def resample_nearest(frames: list[np.ndarray], n: int = SEQ_LEN) -> np.ndarray:
    if len(frames) == 1:
        return np.stack([frames[0]] * n)
    pick = [int(_js_round(i * (len(frames) - 1) / (n - 1))) for i in range(n)]
    return np.stack([frames[i] for i in pick])


def _js_round(x: float) -> int:
    """JavaScript Math.round (halves round up), not Python's banker's rounding."""
    return int(np.floor(x + 0.5))


def frames_to_sequence(frames: list[tuple[np.ndarray, bool]]):
    """Recording -> (SEQ_LEN, FEATURE_DIM) model input, or None when too few signing frames.
    Frames where the body was not found should be passed as (zeros, False), like the app does."""
    trimmed = trim_to_active(frames)
    if len(trimmed) < MIN_SIGN_FRAMES:
        return None
    return resample_nearest([f for f, _ in trimmed]).astype(np.float32)


# ---- Mirroring (left-handed signers, mirrored cameras) ------------------------------------------
# Pose order: nose, L shoulder, R shoulder, L elbow, R elbow, L wrist, R wrist
_POSE_SWAP = [0, 2, 1, 4, 3, 6, 5]
# Face order: nose tip, lip top, lip bottom, mouth L/R, eye L/R, brow L/R, brow2 L/R
_FACE_SWAP = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]


def mirror_lr(X: np.ndarray) -> np.ndarray:
    """Mirror sequences left<->right: negate x and swap left/right points and hands.
    Works on (..., FEATURE_DIM). Missing parts (all zeros) stay zeros."""
    X = np.asarray(X)
    pts = X.reshape(*X.shape[:-1], FEATURE_DIM // 3, 3).copy()
    pts[..., 0] *= -1.0
    out = np.empty_like(pts)
    n_pose, n_hand = len(POSE_IDX), HAND_POINTS
    out[..., :n_pose, :] = pts[..., _POSE_SWAP, :]
    out[..., n_pose:n_pose + n_hand, :] = pts[..., n_pose + n_hand:n_pose + 2 * n_hand, :]
    out[..., n_pose + n_hand:n_pose + 2 * n_hand, :] = pts[..., n_pose:n_pose + n_hand, :]
    face0 = n_pose + 2 * n_hand
    out[..., face0:, :] = pts[..., face0:, :][..., _FACE_SWAP, :]
    out = np.where(out == 0.0, 0.0, out)  # turn -0.0 back into 0.0
    return out.reshape(X.shape).astype(X.dtype)
