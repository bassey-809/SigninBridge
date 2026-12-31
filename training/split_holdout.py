"""Split converted recordings into a training folder and a held-out folder of PEOPLE the model never
sees, so the measured accuracy is honest (a random split puts the same person in both and flatters it).

Held out: 4 of Google's 21 signers and ASL Citizen's own test signers. The folders contain symbolic
links, so nothing is copied.

    python split_holdout.py --google fullconv --citizen bundle/asl_citizen \
        --citizen-test ASL_Citizen/splits/test.csv --wlasl bundle/wlasl --out final
    python train.py --data final/train --mirror --balance --units 192 --aug-factor 1 --batch 128
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

HOLD_GOOGLE = {'kaggle-2044', 'kaggle-28656', 'kaggle-36257', 'kaggle-53618'}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--google', type=Path, required=True, help='output of fetch_kaggle_asl_full.py')
    ap.add_argument('--citizen', type=Path, help='ASL Citizen samples (extract_video_landmarks.py output)')
    ap.add_argument('--citizen-test', type=Path, help="ASL Citizen's splits/test.csv (its test signers are held out)")
    ap.add_argument('--wlasl', type=Path, help='WLASL samples (all used for training)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    hold_citizen = set()
    if args.citizen_test:
        hold_citizen = {f"citizen-{r['Participant ID']}" for r in csv.DictReader(args.citizen_test.open())}
    shutil.rmtree(args.out, ignore_errors=True)
    counts = {'train': 0, 'holdout': 0}

    def link(src: Path, part: str, prefix: str) -> None:
        dst = args.out / part / f'{prefix}_{src.parent.name}_{src.name}'
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src.resolve(), dst)
        counts[part] += 1

    for f in args.google.glob('*/*.json'):
        link(f, 'holdout' if json.loads(f.read_text())['signer'] in HOLD_GOOGLE else 'train', 'google')
    if args.wlasl:
        for f in args.wlasl.glob('*/*.json'):
            link(f, 'train', 'wlasl')
    if args.citizen:
        for f in args.citizen.glob('*/*.json'):
            link(f, 'holdout' if json.loads(f.read_text())['signer'] in hold_citizen else 'train', 'citizen')
    print(counts)


if __name__ == '__main__':
    main()
