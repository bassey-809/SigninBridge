"""The NumPy trainer must learn separable classes and write files TensorFlow.js can read.
Run from training/:  pytest -q"""
import json

import numpy as np

import train_lite
from config import FEATURE_DIM, SEQ_LEN


def test_train_lite_learns_and_exports(tmp_path):
    rng = np.random.default_rng(0)
    X, labels = [], []
    for c, name in enumerate(["AAA", "BBB", "CCC"]):
        base = rng.normal(0, 1, (SEQ_LEN, FEATURE_DIM))
        for _ in range(20):
            X.append(base + rng.normal(0, 0.1, base.shape))
            labels.append(name)
    signers = [f"p{i % 4}" for i in range(len(labels))]
    np.savez(tmp_path / "d.npz", X=np.asarray(X, np.float32), labels=np.array(labels), signers=np.array(signers))
    out = tmp_path / "model"
    assert train_lite.main(["--data", str(tmp_path / "d.npz"), "--out", str(out), "--epochs", "20"]) == 0

    meta = json.loads((out / "labels.json").read_text())
    assert meta["labels"] == ["AAA", "BBB", "CCC"] and meta["metrics"]["test_accuracy"] >= 0.9
    model = json.loads((out / "model.json").read_text())
    assert model["format"] == "layers-model"
    layers = model["modelTopology"]["model_config"]["config"]["layers"]
    assert layers[0]["config"]["batch_input_shape"] == [None, SEQ_LEN, FEATURE_DIM]
    assert layers[-1]["config"]["units"] == 3 and layers[-1]["config"]["activation"] == "softmax"
    manifest = model["weightsManifest"][0]
    size = sum(int(np.prod(w["shape"])) * 4 for w in manifest["weights"])
    assert (out / manifest["paths"][0]).stat().st_size == size
