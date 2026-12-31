"""Measure the model on held-out signers (people it never saw) and store the result in labels.json,
where the app shows it ("Accuracy, new signers").

Two figures, one per vocabulary setting in the app:
  extended: all signs allowed, on every held-out recording;
  core:     only the signs listed in labels.json "core" allowed, on recordings of those signs.

    python eval_holdout.py --model artifacts/model.h5 --labels ../frontend/public/models/signbridge/labels.json \
        --data final/holdout [--core-from core_labels.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def measure(probs: np.ndarray, y: np.ndarray, signers: list[str]) -> dict:
    pred, conf = probs.argmax(1), probs.max(1)
    hi = conf >= 0.75
    return {'accuracy': round(float((pred == y).mean()), 4), 'samples': int(len(y)), 'signers': len(set(signers)),
            'confidentShare': round(float(hi.mean()), 4),
            'confidentAccuracy': round(float((pred[hi] == y[hi]).mean()), 4) if hi.any() else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True, help='folder of held-out recordings (searched recursively)')
    ap.add_argument('--core-from', type=Path, help='labels.json whose "labels" (or "core") list is the core vocabulary')
    args = ap.parse_args()

    import tensorflow as tf
    meta = json.loads(args.labels.read_text())
    labels = meta['labels']
    if args.core_from:
        src = json.loads(args.core_from.read_text())
        meta['core'] = [g for g in src.get('core', src['labels']) if g in labels]
    X, y, who = [], [], []
    for f in sorted(args.data.rglob('*.json')):
        r = json.loads(f.read_text())
        if r['label'] in labels and len(r['frames']) == 30:
            X.append(r['frames']); y.append(labels.index(r['label'])); who.append(r.get('signer', '?'))
    X, y = np.array(X, np.float32), np.array(y)
    probs = tf.keras.models.load_model(args.model).predict(X, verbose=0)
    held = {'extended': measure(probs, y, who)}
    core = meta.get('core') or []
    if core:
        idx = [labels.index(g) for g in core]
        m = np.isin(y, idx)
        p = probs[m][:, idx]
        p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
        yc = np.array([idx.index(v) for v in y[m]])
        held['core'] = measure(p, yc, [w for w, k in zip(who, m) if k])
        recall = {g: round(float((p.argmax(1)[yc == i] == i).mean()), 2) for i, g in enumerate(core) if (yc == i).any()}
        print('core recall:', ' '.join(f'{g} {v:.2f}' for g, v in recall.items()))
    meta['heldOut'] = held
    args.labels.write_text(json.dumps(meta, separators=(',', ':')))
    print(json.dumps(held, indent=1))


if __name__ == '__main__':
    main()
