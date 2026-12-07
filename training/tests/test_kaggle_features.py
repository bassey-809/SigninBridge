"""The Python feature code must give the same numbers as the browser (frontend/src/lib/features.ts).
The expected values in fixtures/features_expected_ts.json were produced by running features.ts on
fixtures/features_raw.json. Run from training/:  pytest -q"""
import json
from pathlib import Path

import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from kaggle_features import extract_features, frames_to_sequence, mirror_lr, resample_nearest

FIX = Path(__file__).parent / "fixtures"


def _arr(points):
    return None if points is None else np.asarray(points, dtype=np.float64)


def test_matches_browser_features():
    raw = json.loads((FIX / "features_raw.json").read_text())
    expected = json.loads((FIX / "features_expected_ts.json").read_text())
    assert len(raw["raw"]) == len(expected)
    for frame, exp in zip(raw["raw"], expected):
        got = extract_features(_arr(frame["pose"]), [_arr(h) for h in frame["hands"]], _arr(frame["face"]),
                               raw["aspect"])
        if exp is None:
            assert got is None
            continue
        f, active = got
        assert active == exp["hands"]
        np.testing.assert_allclose(f, exp["f"], atol=1e-9)


def test_resample_uses_javascript_rounding():
    frames = [np.full(FEATURE_DIM, i, dtype=np.float64) for i in range(3)]
    out = resample_nearest(frames, 5)  # positions 0, 0.5, 1, 1.5, 2 -> JS rounds halves up
    assert out[:, 0].tolist() == [0, 1, 1, 2, 2]


def test_frames_to_sequence_trims_and_rejects_short():
    still = (np.zeros(FEATURE_DIM), False)
    sign = [(np.full(FEATURE_DIM, 0.5), True)] * 8
    seq = frames_to_sequence([still] * 3 + sign + [still] * 3)
    assert seq.shape == (SEQ_LEN, FEATURE_DIM) and np.all(seq == 0.5)
    assert frames_to_sequence([still] * 3 + sign[:5]) is None


def test_mirror_swaps_hands_and_negates_x():
    x = np.zeros((1, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    x[..., 21] = 0.7   # left hand, first point, x
    x[..., 22] = 0.2   # left hand, first point, y
    m = mirror_lr(x)
    assert np.all(m[..., 21] == 0) and np.all(m[..., 84] == -0.7) and np.all(m[..., 85] == 0.2)
    np.testing.assert_array_equal(mirror_lr(m), x)
    assert not np.signbit(m[m == 0]).any()
