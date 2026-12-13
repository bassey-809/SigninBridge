"""Tests for the NumPy data pipeline. Run from training/:  pytest -q"""
import json

import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from data import (augment, confusion_matrix, filter_labels, load_samples, per_class_report,
                  stratified_split)


def sample(label, fill=0.3):
    return {"label": label, "frames": np.full((SEQ_LEN, FEATURE_DIM), fill).tolist()}


def test_load_samples_folder_and_bundle(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "1.json").write_text(json.dumps(sample("HELLO")))
    (tmp_path / "bundle.json").write_text(json.dumps({"samples": [sample("YES"), sample("NO")]}))
    X, y, report = load_samples(tmp_path)
    assert X.shape == (3, SEQ_LEN, FEATURE_DIM)
    assert sorted(y) == ["HELLO", "NO", "YES"]
    assert report["skipped"] == {}


def test_load_samples_skips_bad_records(tmp_path):
    bad_shape = {"label": "X", "frames": [[0.0] * 3]}
    nan = sample("Y")
    nan["frames"][0][0] = float("nan")
    (tmp_path / "a.json").write_text(json.dumps([sample("OK"), bad_shape, nan, {"label": "", "frames": []}]))
    (tmp_path / "broken.json").write_text("{not json")
    X, y, report = load_samples(tmp_path)
    assert y == ["OK"]
    assert report["skipped"]["wrong shape"] >= 1
    assert report["skipped"]["unreadable file"] == 1
    assert report["skipped"]["bad label"] == 1


def test_filter_labels_prefix_and_min():
    X = np.zeros((6, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    y = ["A", "A", "A", "FS-B", "FS-B", "C"]
    X2, y2, dropped = filter_labels(X, y, exclude_prefixes=("FS-",), min_samples=2)
    assert y2 == ["A", "A", "A"]
    assert set(dropped) == {"FS-B", "C"}


def test_stratified_split_has_no_overlap_and_covers_all_classes():
    y = ["A"] * 20 + ["B"] * 20 + ["C"] * 3
    tr, va, te = stratified_split(y, 0.15, 0.15, seed=1)
    all_idx = np.concatenate([tr, va, te])
    assert len(set(all_idx.tolist())) == len(all_idx) == len(y)
    arr = np.asarray(y)
    for c in ("A", "B"):
        assert (arr[te] == c).sum() >= 1 and (arr[va] == c).sum() >= 1
    assert (arr[tr] == "C").sum() == 3  # tiny class stays in training


def test_augment_keeps_shape_and_missing_parts_zero():
    rng = np.random.default_rng(0)
    X = np.random.default_rng(1).normal(size=(4, SEQ_LEN, FEATURE_DIM)).astype(np.float32)
    X[:, :, 21:84] = 0.0  # left hand missing
    out = augment(X, rng)
    assert out.shape == X.shape and out.dtype == np.float32
    assert np.all(out[:, :, 21:84] == 0.0)
    assert not np.allclose(out[:, :, :21], X[:, :, :21])


def test_confusion_and_per_class():
    cm = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    rep = per_class_report(cm, ["A", "B"])
    assert rep["A"]["recall"] == 0.5 and rep["A"]["precision"] == 1.0
    assert rep["B"]["precision"] == 2 / 3


def test_mirror_swaps_sides_and_is_its_own_inverse():
    from data import mirror
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2, SEQ_LEN, FEATURE_DIM)).astype(np.float32)
    pts = X.reshape(2, SEQ_LEN, -1, 3)
    m = mirror(X).reshape(2, SEQ_LEN, -1, 3)
    # left shoulder (pose slot 1) becomes the flipped right shoulder (slot 2)
    assert np.allclose(m[..., 1, 0], -pts[..., 2, 0]) and np.allclose(m[..., 1, 1], pts[..., 2, 1])
    # left-hand block (points 7..27) becomes the flipped right-hand block (28..48)
    assert np.allclose(m[..., 7:28, 0], -pts[..., 28:49, 0])
    assert np.allclose(mirror(mirror(X)), X)
