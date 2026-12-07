"""Tests for the Kaggle importer and the new training-data helpers. They build a tiny fake
asl-signs zip, so no download (and no pyarrow) is needed. Run from training/:  pytest -q"""
import io
import json
import zipfile

import numpy as np
import pytest

import import_kaggle
from config import FEATURE_DIM, SEQ_LEN
from data import load_any, signer_split


def fake_clip(n_frames=40, hand_up=True, seed=0):
    """A long table like the Kaggle parquet files: one row per landmark per frame."""
    rng = np.random.default_rng(seed)
    rows = {c: [] for c in import_kaggle.COLUMNS}
    for f in range(n_frames):
        pose = rng.normal(0.5, 0.05, (33, 3))
        pose[11, :2], pose[12, :2] = (0.68, 0.62), (0.32, 0.62)  # subject's left shoulder on image right
        pose[15, :2], pose[16, :2] = (0.7, 0.55), (0.3, 0.9)
        hand_y = 0.55 if hand_up and 5 <= f < 35 else 1.2
        parts = {"pose": pose, "face": rng.normal([0.5, 0.35, 0], 0.03, (468, 3)),
                 "left_hand": rng.normal([0.7, hand_y, 0], 0.02, (21, 3)),
                 "right_hand": np.full((21, 3), np.nan)}  # missing hand = NaN rows, as in Kaggle
        for kind, pts in parts.items():
            for i, (x, y, z) in enumerate(pts):
                rows["frame"].append(f); rows["type"].append(kind); rows["landmark_index"].append(i)
                rows["x"].append(x); rows["y"].append(y); rows["z"].append(z)
    return {k: np.asarray(v) for k, v in rows.items()}


def test_convert_table_gives_model_input():
    seq = import_kaggle.convert_table(fake_clip(), 0.75)
    assert isinstance(seq, np.ndarray) and seq.shape == (SEQ_LEN, FEATURE_DIM)
    assert np.isfinite(seq).all()
    left = seq[:, 21:84]
    right = seq[:, 84:147]
    assert np.abs(left).sum() > 0 and np.abs(right).sum() == 0  # the hand went to the subject's left


def test_convert_table_rejects_clip_without_signing():
    assert import_kaggle.convert_table(fake_clip(hand_up=False), 0.75) == "too few frames with raised hands"


def _write_fake_zip(tmp_path):
    rows = [("hello", 1), ("hello", 2), ("yes", 1), ("yes", 3), ("owie", 2), ("zebra", 1)]
    csv_lines = ["path,participant_id,sequence_id,sign"]
    z = zipfile.ZipFile(tmp_path / "asl-signs.zip", "w")
    for i, (sign, pid) in enumerate(rows):
        rel = f"train_landmark_files/{pid}/{i}.npz"
        csv_lines.append(f"{rel},{pid},{i},{sign}")
        buf = io.BytesIO()
        np.savez(buf, **fake_clip(seed=i))
        z.writestr(rel, buf.getvalue())
    z.writestr("train.csv", "\n".join(csv_lines) + "\n")
    z.close()
    return tmp_path / "asl-signs.zip"


@pytest.fixture
def npz_reader(monkeypatch):
    def read(fh):
        with np.load(fh) as d:
            return {k: d[k] for k in d.files}
    monkeypatch.setattr(import_kaggle, "read_table", read)


def test_import_end_to_end(tmp_path, npz_reader, capsys):
    src = _write_fake_zip(tmp_path)
    out = tmp_path / "k.npz"
    assert import_kaggle.main(["--source", str(src), "--out", str(out), "--workers", "1"]) == 0
    with np.load(out) as d:
        assert d["X"].shape == (5, SEQ_LEN, FEATURE_DIM)  # zebra is not in the default list
        assert sorted(set(d["labels"].tolist())) == ["HELLO", "PAIN", "YES"]
        assert "kaggle-2" in d["signers"].tolist()
    X, y, rep = load_any([out])
    assert X.dtype == np.float32 and len(y) == 5 and len(rep["signers"]) == 5


def test_choose_signs_custom_and_unknown():
    avail = {"hello", "TV", "owie"}
    assert import_kaggle.choose_signs("TV,owie", avail) == {"TV": "TV", "owie": "PAIN"}
    with pytest.raises(SystemExit):
        import_kaggle.choose_signs("doctor", avail)


def test_load_any_mixes_json_and_npz(tmp_path):
    (tmp_path / "rec").mkdir()
    sample = {"label": "HELP", "signer": "BA", "frames": np.zeros((SEQ_LEN, FEATURE_DIM)).tolist()}
    (tmp_path / "rec" / "a.json").write_text(json.dumps(sample))
    np.savez(tmp_path / "b.npz", X=np.ones((2, SEQ_LEN, FEATURE_DIM), np.float16),
             labels=np.array(["YES", "NO"]), signers=np.array(["k1", "k2"]))
    X, y, rep = load_any([tmp_path / "rec", tmp_path / "b.npz"])
    assert X.shape[0] == 3 and y == ["HELP", "YES", "NO"] and rep["signers"] == ["BA", "k1", "k2"]


def test_signer_split_keeps_people_apart():
    signers = [f"p{i % 6}" for i in range(120)]
    y = [f"S{i % 4}" for i in range(120)]
    tr, va, te = signer_split(y, signers, 0.15, 0.15, seed=1)
    s = np.asarray(signers)
    assert len(tr) and len(va) and len(te)
    assert not (set(s[tr]) & set(s[te])) and not (set(s[tr]) & set(s[va])) and not (set(s[va]) & set(s[te]))
    assert len(tr) + len(va) + len(te) == 120
    with pytest.raises(ValueError):
        signer_split(y[:4], ["a", "b", "a", "b"])
