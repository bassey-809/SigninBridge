"""Fine-tune a trained model for a few epochs with extra weight on signs it gets wrong too often.

Used to fix NURSE being read as DOCTOR (both tap the wrist; NURSE has only ~25 training samples):

    python finetune.py --model /data/m270/model.h5 --labels /data/m270/labels.json \
        --data /data/final/train --out /data/m270ft --boost NURSE=4 DOCTOR=1.5 MEDICINE=1.5

Starts from the given Keras model, keeps the usual square-root class balancing and augmentation
(including left/right mirroring), and trains on every sample of the boosted signs plus a random
share of the rest (--other-share) so it fits in memory. Writes model.h5, the TensorFlow.js files and
labels.json to --out. Measure the result with eval_holdout.py before shipping it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from data import augment, load_samples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, required=True, help='Keras .h5 model to start from')
    ap.add_argument('--labels', type=Path, required=True, help='labels.json that belongs to the model')
    ap.add_argument('--data', type=Path, required=True, help='training recordings (not the held-out people)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--boost', nargs='+', default=['NURSE=4', 'DOCTOR=1.5', 'MEDICINE=1.5'], help='SIGN=weight')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--other-share', type=float, default=0.35, help='share of the other signs to train on')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import tensorflow as tf
    from export import export_tfjs

    labels = json.loads(args.labels.read_text())['labels']
    boost = {k: float(v) for k, v in (b.split('=') for b in args.boost)}
    for g in boost:
        if g not in labels:
            ap.error(f'{g} is not one of the model\'s signs')

    X, y, _ = load_samples(args.data)
    keep = np.array([l in labels for l in y])
    X, yi = X[keep], np.array([labels.index(l) for l in np.array(y)[keep]])
    focus = [labels.index(g) for g in boost]
    rng = np.random.default_rng(args.seed)
    sel = np.isin(yi, focus) | (rng.random(len(yi)) < args.other_share)
    X, yi = X[sel].astype(np.float32), yi[sel]
    print(f'training on {len(yi)} recordings')

    counts = np.bincount(yi, minlength=len(labels)).astype(float)
    weights = (counts.mean() / np.maximum(counts, 1)) ** 0.5
    for g, b in boost.items():
        weights[labels.index(g)] *= b

    model = tf.keras.models.load_model(args.model)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    for _ in range(args.epochs):
        model.fit(augment(X, rng, mirror_prob=0.5), yi, batch_size=128, epochs=1, verbose=2,
                  class_weight={i: float(w) for i, w in enumerate(weights)})

    args.out.mkdir(parents=True, exist_ok=True)
    h5 = args.out / 'model.h5'
    model.save(h5)
    export_tfjs(model, args.out, h5)
    shutil.copy(args.labels, args.out / 'labels.json')
    print(f'written to {args.out}; now run eval_holdout.py on it')


if __name__ == '__main__':
    main()
