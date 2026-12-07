"""Train the SignBridge sign recogniser and export it for the browser.

Typical use (from the training/ folder):
    python train.py                       # reads ../backend/data/dataset, writes into ../frontend/public/models/signbridge
    python train.py --arch gru --epochs 200
    python train.py --smoke-test          # checks the pipeline on SYNTHETIC data (the model is meaningless!)
    python train.py --data kaggle_asl.npz --mirror --split-by-signer --aug-factor 1   # Kaggle data (import_kaggle.py)
    python train.py --data kaggle_asl.npz ../backend/data/dataset --mirror --split-by-signer --aug-factor 1   # + yours

Accuracy is measured on a held-out TEST split the model never trains or tunes on, and written to
reports/metrics.json, reports/metrics.md and labels.json. Nothing here is hard-coded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from data import (augment, confusion_matrix, filter_labels, load_any, per_class_report, signer_split,
                  stratified_split)
from kaggle_features import mirror_lr

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", default=[str(HERE.parent / "backend" / "data" / "dataset")],
                   help="one or more recording folders, .json files or .npz bundles (from import_kaggle.py)")
    p.add_argument("--out", default=str(HERE.parent / "frontend" / "public" / "models" / "signbridge"),
                   help="where the TensorFlow.js model + labels.json are written")
    p.add_argument("--arch", default="lstm", choices=["lstm", "gru", "conv"])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--min-samples", type=int, default=8, help="drop signs with fewer samples than this")
    p.add_argument("--aug-factor", type=int, default=6, help="augmented copies of each training sample")
    p.add_argument("--include-fingerspelling", action="store_true",
                   help="also train on FS-* letter labels (default: they are only used by the avatar)")
    p.add_argument("--mirror", action="store_true",
                   help="add left/right mirrored copies of the TRAINING samples (helps with left-handed signers)")
    p.add_argument("--split-by-signer", action="store_true",
                   help="test on people never seen in training (honest accuracy; needs 3+ signers)")
    p.add_argument("--language", default="ASL")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="use synthetic data to test the pipeline only")
    return p.parse_args()


def synthetic_data(n_classes: int = 5, per_class: int = 30, seed: int = 0):
    """Random but class-specific motion templates. ONLY for checking the pipeline works."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, SEQ_LEN)[:, None]
    X, y = [], []
    for c in range(n_classes):
        freq = rng.uniform(0.5, 3.0, (1, FEATURE_DIM))
        phase = rng.uniform(0, 6.28, (1, FEATURE_DIM))
        template = np.sin(2 * np.pi * freq * t + phase) * 0.8
        for _ in range(per_class):
            X.append(template + rng.normal(0, 0.15, template.shape))
            y.append(f"SYNTH{c}")
    return np.asarray(X, dtype=np.float32), y


def main() -> int:
    args = parse_args()
    smoke = args.smoke_test
    np.random.seed(args.seed)

    if smoke:
        print("*** SMOKE TEST: synthetic data. The resulting model is meaningless. ***")
        X, y = synthetic_data()
        signers = [f"s{i % 5}" for i in range(len(y))]
        out_dir = HERE / "smoke_out" if args.out == parser_default_out() else Path(args.out)
    else:
        try:
            X, y, report = load_any(args.data)
        except (FileNotFoundError, ValueError) as e:
            print(f"ERROR: {e}")
            return 1
        signers = report["signers"]
        print(f"Loaded {report['loaded']} samples from {report['files']} file(s); skipped: {report['skipped'] or 'none'}")
        out_dir = Path(args.out)

    excluded = () if (args.include_fingerspelling or smoke) else ("FS-",)
    y_before = y
    X, y, dropped = filter_labels(X, y, exclude_prefixes=excluded, min_samples=args.min_samples)
    signers = [s for s, lab in zip(signers, y_before) if lab not in dropped]
    for label, why in sorted(dropped.items()):
        print(f"  dropped {label}: {why}")

    labels = sorted(set(y))
    if len(labels) < 2:
        print("ERROR: need at least 2 signs with enough samples. Record more data with the Collect page.")
        return 1
    index = {l: i for i, l in enumerate(labels)}
    yi = np.array([index[l] for l in y], dtype=np.int32)

    if args.split_by_signer:
        try:
            tr, va, te = signer_split(y, signers, args.val, args.test, args.seed)
        except ValueError as e:
            print(f"ERROR: {e}")
            return 1
        sig = [str(x) for x in signers]
        print(f"Split by signer: test people {sorted({sig[i] for i in te})}, validation people {sorted({sig[i] for i in va})}")
    else:
        tr, va, te = stratified_split(y, args.val, args.test, args.seed)
    if len(va) == 0 or len(te) == 0:
        print("ERROR: not enough samples per sign to make validation and test splits (need >= 5 per sign).")
        return 1
    print(f"{len(labels)} signs | train {len(tr)}  val {len(va)}  test {len(te)}")
    smallest = min(np.bincount(yi))
    if smallest < 20 and not smoke:
        print(f"WARNING: the smallest class has only {smallest} samples; 30+ per sign from several sessions is recommended.")

    # Augment ONLY the training split.
    rng = np.random.default_rng(args.seed)
    base_X, base_y = X[tr], yi[tr]
    if args.mirror:
        base_X = np.concatenate([base_X, mirror_lr(base_X)])
        base_y = np.concatenate([base_y, base_y])
    Xtr = [base_X] + [augment(base_X, rng) for _ in range(max(0, args.aug_factor))]
    Xtr = np.concatenate(Xtr)
    ytr = np.tile(base_y, 1 + max(0, args.aug_factor))
    print(f"Training on {len(Xtr)} sequences after mirroring/augmentation")

    # Import TensorFlow only now (after data checks, so errors above are fast).
    try:
        import tensorflow as tf  # noqa: WPS433
    except ImportError:
        print("\nERROR: TensorFlow is not installed in this Python environment.")
        print("Use Python 3.10 or 3.11 and run: pip install -r requirements.txt   (see README, section Training)")
        return 1
    from model import build_model

    tf.keras.utils.set_random_seed(args.seed)
    model = build_model(len(labels), args.arch)
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5),
    ]
    model.fit(Xtr, ytr, validation_data=(X[va], yi[va]), epochs=args.epochs,
              batch_size=args.batch, shuffle=True, callbacks=callbacks, verbose=2)

    # Honest evaluation on data the model has never seen.
    probs = model.predict(X[te], verbose=0)
    pred = probs.argmax(axis=1)
    acc = float((pred == yi[te]).mean())
    cm = confusion_matrix(yi[te], pred, len(labels))
    metrics = {
        "test_accuracy": acc,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "per_class": per_class_report(cm, labels),
        "confusion_matrix": cm.tolist(),
        "split": "by signer" if args.split_by_signer else "random",
        "data": [str(d) for d in args.data] if not smoke else ["synthetic"],
        "note": ("Measured on people the model never saw during training (split by signer)."
                 if args.split_by_signer else
                 "Measured on a held-out random split. If train and test samples come from the same person "
                 "and session this OVER-estimates real-world accuracy."),
    }
    print(f"\nTEST accuracy: {acc:.3f} on {len(te)} samples")

    artifacts = HERE / "artifacts"
    reports = HERE / "reports"
    artifacts.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    h5 = artifacts / "model.h5"
    model.save(str(h5))

    meta = {
        "version": 1, "language": args.language, "labels": labels, "seqLen": SEQ_LEN, "featureDim": FEATURE_DIM,
        "arch": args.arch, "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smokeTest": smoke,
        "metrics": {k: metrics[k] for k in ("test_accuracy", "n_train", "n_val", "n_test")},
    }
    (reports / "metrics.json").write_text(json.dumps({**meta, **metrics}, indent=2), encoding="utf-8")
    (reports / "metrics.md").write_text(render_markdown(meta, metrics, labels), encoding="utf-8")
    print(f"Reports written to {reports}")

    if not args.no_export:
        from export import export_tfjs, write_labels
        if export_tfjs(model, out_dir, h5):
            write_labels(out_dir, meta)
            print(f"labels.json written to {out_dir}")
    return 0


def parser_default_out() -> str:
    return str(HERE.parent / "frontend" / "public" / "models" / "signbridge")


def render_markdown(meta: dict, m: dict, labels: list[str]) -> str:
    lines = [f"# Recogniser evaluation ({meta['trainedAt']})", "",
             f"- architecture: {meta['arch']}", f"- signs: {len(labels)}",
             f"- train/val/test samples: {m['n_train']}/{m['n_val']}/{m['n_test']}",
             f"- split: {m.get('split', 'random')}; data: {', '.join(m.get('data', []))}",
             f"- **test accuracy: {m['test_accuracy']:.3f}** (on {m['n_test']} held-out samples)"]
    if meta["smokeTest"]:
        lines.append("- **SMOKE TEST on synthetic data: this number says nothing about real signing.**")
    lines += ["", f"> {m['note']}", "", "| sign | precision | recall | test samples |", "|---|---|---|---|"]
    for label, r in m["per_class"].items():
        p = "n/a" if r["precision"] is None else f"{r['precision']:.2f}"
        rc = "n/a" if r["recall"] is None else f"{r['recall']:.2f}"
        lines.append(f"| {label} | {p} | {rc} | {r['support']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
