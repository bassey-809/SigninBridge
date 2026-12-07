"""Train a small sign recogniser with NumPy only (no TensorFlow needed) and export it for the browser.

Use this when TensorFlow will not install, or for a quick demo model. It trains a compact network
    landmarks (30 x 180) -> Flatten -> Dense(64, ReLU) -> Dense(n_signs, softmax)
with the same augmentation as train.py plus left/right mirroring, and writes the TensorFlow.js
"layers" files the app loads (model.json + weights + labels.json).

    python train_lite.py                                  # your recordings (../backend/data/dataset)
    python train_lite.py --data kaggle_asl.npz ../backend/data/dataset --split-by-signer

For bigger vocabularies the LSTM in train.py (TensorFlow) is more accurate; this network has no
memory of order beyond the fixed 30-frame layout, so it suits a handful of clearly different signs.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from data import augment, confusion_matrix, filter_labels, load_any, per_class_report, signer_split, stratified_split
from kaggle_features import mirror_lr

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "frontend" / "public" / "models" / "signbridge"


# ---- Network ----------------------------------------------------------------------------------
class MLP:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator):
        lim1 = np.sqrt(6 / (n_in + n_hidden))
        lim2 = np.sqrt(6 / (n_hidden + n_out))
        self.p = {
            "W1": rng.uniform(-lim1, lim1, (n_in, n_hidden)).astype(np.float32),
            "b1": np.zeros(n_hidden, np.float32),
            "W2": rng.uniform(-lim2, lim2, (n_hidden, n_out)).astype(np.float32),
            "b2": np.zeros(n_out, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X: np.ndarray, drop: float = 0.0, rng=None):
        x = X.reshape(len(X), -1)
        h_pre = x @ self.p["W1"] + self.p["b1"]
        h = np.maximum(h_pre, 0)
        mask = None
        if drop > 0:
            mask = (rng.random(h.shape) >= drop).astype(np.float32) / (1 - drop)
            h = h * mask
        z = h @ self.p["W2"] + self.p["b2"]
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        probs = e / e.sum(axis=1, keepdims=True)
        return probs, (x, h_pre, h, mask)

    def step(self, X, y, lr: float, l2: float, drop: float, rng) -> float:
        probs, (x, h_pre, h, mask) = self.forward(X, drop, rng)
        n = len(y)
        loss = float(-np.log(probs[np.arange(n), y] + 1e-9).mean())
        dz = probs.copy()
        dz[np.arange(n), y] -= 1
        dz /= n
        g = {"W2": h.T @ dz + l2 * self.p["W2"], "b2": dz.sum(0)}
        dh = dz @ self.p["W2"].T
        if mask is not None:
            dh *= mask
        dh *= (h_pre > 0)
        g["W1"] = x.T @ dh + l2 * self.p["W1"]
        g["b1"] = dh.sum(0)
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in self.p:  # Adam
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return loss

    def predict(self, X):
        return self.forward(X)[0]


# ---- Augmentation -----------------------------------------------------------------------------
def time_jitter(X: np.ndarray, rng, max_cut: float = 0.15) -> np.ndarray:
    """Cut a little off the start/end and stretch back to SEQ_LEN (signs start/stop at different times)."""
    out = np.empty_like(X)
    n = X.shape[1]
    for i in range(len(X)):
        a = int(rng.integers(0, int(n * max_cut) + 1))
        b = n - int(rng.integers(0, int(n * max_cut) + 1))
        idx = np.round(np.linspace(a, b - 1, n)).astype(int)
        out[i] = X[i, idx]
    return out


def make_batch(X, y, rng, mirror: bool):
    Xb = time_jitter(augment(X, rng), rng)
    if mirror:
        flip = rng.random(len(Xb)) < 0.5
        Xb[flip] = mirror_lr(Xb[flip])
    return Xb, y


# ---- Export (TensorFlow.js layers format) -----------------------------------------------------
def _dense_config(name: str, units: int, activation: str) -> dict:
    return {"class_name": "Dense", "config": {
        "name": name, "trainable": True, "dtype": "float32", "units": units, "activation": activation,
        "use_bias": True,
        "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
        "bias_initializer": {"class_name": "Zeros", "config": {}},
        "kernel_regularizer": None, "bias_regularizer": None, "activity_regularizer": None,
        "kernel_constraint": None, "bias_constraint": None}}


def export_tfjs(net: MLP, out_dir: Path, n_classes: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden = net.p["W1"].shape[1]
    topology = {
        "class_name": "Sequential",
        "config": {"name": "signbridge_lite", "layers": [
            {"class_name": "InputLayer", "config": {"batch_input_shape": [None, SEQ_LEN, FEATURE_DIM],
                                                     "dtype": "float32", "sparse": False, "name": "landmarks"}},
            {"class_name": "Flatten", "config": {"name": "flatten", "trainable": True, "dtype": "float32",
                                                 "data_format": "channels_last"}},
            _dense_config("hidden", hidden, "relu"),
            _dense_config("probs", n_classes, "softmax"),
        ]},
        "keras_version": "2.15.0", "backend": "tensorflow",
    }
    weights = [("hidden/kernel", net.p["W1"]), ("hidden/bias", net.p["b1"]),
               ("probs/kernel", net.p["W2"]), ("probs/bias", net.p["b2"])]
    shard = "group1-shard1of1.bin"
    blob = b"".join(np.ascontiguousarray(w, dtype="<f4").tobytes() for _, w in weights)
    (out_dir / shard).write_bytes(blob)
    model_json = {
        "format": "layers-model", "generatedBy": "signbridge train_lite.py", "convertedBy": None,
        # Same nesting as the official TensorFlow.js converter output for Keras models.
        "modelTopology": {"keras_version": topology.pop("keras_version"), "backend": topology.pop("backend"),
                          "model_config": topology},
        "weightsManifest": [{"paths": [shard], "weights": [
            {"name": n, "shape": list(w.shape), "dtype": "float32"} for n, w in weights]}],
    }
    (out_dir / "model.json").write_text(json.dumps(model_json), encoding="utf-8")
    # Remove weight shards left by an earlier (bigger) TensorFlow export, so the folder is unambiguous.
    for old in out_dir.glob("group1-shard*"):
        if old.name != shard:
            old.unlink()


# ---- Main -------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", default=[str(HERE.parent / "backend" / "data" / "dataset")])
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--min-samples", type=int, default=8)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--split-by-signer", action="store_true")
    p.add_argument("--language", default="ASL")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source-note", default="", help="free text stored in labels.json (where the data came from)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    try:
        X, y, rep = load_any(args.data)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1
    signers = rep["signers"]
    y0 = y
    X, y, dropped = filter_labels(X, y, exclude_prefixes=("FS-",), min_samples=args.min_samples)
    signers = [s for s, lab in zip(signers, y0) if lab not in dropped]
    for lab, why in sorted(dropped.items()):
        print(f"  dropped {lab}: {why}")
    labels = sorted(set(y))
    if len(labels) < 2:
        print("ERROR: need at least 2 signs with enough samples.")
        return 1
    yi = np.array([labels.index(l) for l in y])
    split = signer_split(y, signers, seed=args.seed) if args.split_by_signer else stratified_split(y, seed=args.seed)
    tr, va, te = split
    fit = np.concatenate([tr, va])  # small data: train on train+val with a fixed schedule
    print(f"{len(X)} samples, {len(labels)} signs: {', '.join(labels)} | train {len(fit)}  test {len(te)}")

    def train(idx):
        net = MLP(SEQ_LEN * FEATURE_DIM, args.hidden, len(labels), np.random.default_rng(args.seed))
        for ep in range(args.epochs):
            order = rng.permutation(idx)
            losses = []
            for s in range(0, len(order), args.batch):
                b = order[s:s + args.batch]
                Xb, yb = make_batch(X[b], yi[b], rng, not args.no_mirror)
                losses.append(net.step(Xb, yb, args.lr, args.l2, args.dropout, rng))
            if (ep + 1) % 50 == 0:
                print(f"  epoch {ep + 1}: loss {np.mean(losses):.3f}")
        return net

    net = train(fit)
    pred = net.predict(X[te]).argmax(1)
    acc = float((pred == yi[te]).mean())
    cm = confusion_matrix(yi[te], pred, len(labels))
    aug_acc = float((net.predict(make_batch(X[te], yi[te], rng, not args.no_mirror)[0]).argmax(1) == yi[te]).mean())
    print(f"TEST accuracy: {acc:.3f} on {len(te)} held-out samples (on augmented/mirrored copies: {aug_acc:.3f})")

    print("Retraining on all samples for the exported model...")
    final = train(np.arange(len(X)))
    out = Path(args.out)
    export_tfjs(final, out, len(labels))
    meta = {
        "version": 1, "language": args.language, "labels": labels, "seqLen": SEQ_LEN, "featureDim": FEATURE_DIM,
        "arch": "mlp-lite", "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smokeTest": False,
        "metrics": {"test_accuracy": acc, "n_train": int(len(fit)), "n_val": 0, "n_test": int(len(te))},
        "split": "by signer" if args.split_by_signer else "random",
        "source": args.source_note or ", ".join(args.data),
        "per_class": per_class_report(cm, labels),
    }
    (out / "labels.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Model written to {out} (model.json, group1-shard1of1.bin, labels.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
