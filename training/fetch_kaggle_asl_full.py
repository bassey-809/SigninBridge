"""Download and convert the WHOLE Google ASL Signs dataset (Kaggle competition "asl-signs", ~94,000
recordings of 250 signs by 21 Deaf signers) without storing the 40 GB archive.

Each recording is streamed out of Kaggle's zip on its own (HTTP range requests), converted to a
SignBridge sample with convert_kaggle_asl.py, and the raw parquet file is deleted straight away, so
only the converted numbers stay on disk (~3 GB of JSON). Recordings whose hands are never tracked at
signing height are listed in skipped.txt (about 11%). Re-running continues where it stopped.

Needs: pip install kaggle remotezip pandas pyarrow ; a Kaggle API token (~/.kaggle) for an account
that has accepted the competition rules. Takes about two hours with 8 workers.

    python fetch_kaggle_asl_full.py --out path/to/fullconv
    python split_holdout.py --google path/to/fullconv ...   # then train on the training part
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from convert_kaggle_asl import DEFAULT_ASPECT, convert_file

# Google's sign names -> SignBridge glosses (the rest are just upper-cased).
SPECIAL = {'thankyou': 'THANK-YOU', 'bye': 'GOODBYE', 'callonphone': 'CALL-PHONE', 'frenchfries': 'FRENCH-FRIES',
           'glasswindow': 'WINDOW', 'hesheit': 'HE-SHE-IT', 'minemy': 'MY', 'weus': 'WE', 'icecream': 'ICE-CREAM',
           'haveto': 'HAVE-TO', 'owie': 'OWIE', 'shhh': 'SHH', 'TV': 'TV'}


def gloss(sign: str) -> str:
    return SPECIAL.get(sign, sign.upper())


def download_url() -> str:
    """A fresh signed URL for the competition's zip (they expire, so workers ask again on errors)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import ApiDownloadDataFilesRequest
    for attempt in range(20):
        try:
            api = KaggleApi()
            api.authenticate()
            with api.build_kaggle_client() as k:
                r = ApiDownloadDataFilesRequest()
                r.competition_name = 'asl-signs'
                return k.competitions.competition_api_client.download_data_files(r).url
        except Exception as e:  # network hiccup or rate limit: wait and retry
            print(time.strftime('%T'), 'url attempt', attempt, str(e)[:80], flush=True)
            time.sleep(60)
    raise SystemExit('could not get a download URL from Kaggle')


_zip = None
_tmp: str | None = None
_out: Path | None = None


def _init(out: str, tmp_root: str) -> None:
    global _tmp, _out
    _out = Path(out)
    _tmp = tempfile.mkdtemp(prefix='aslz-', dir=tmp_root)


def _remote():
    global _zip
    if _zip is None:
        from remotezip import RemoteZip
        _zip = RemoteZip(download_url())
    return _zip


def _work(row: dict) -> tuple[str, str, str]:
    global _zip
    g = gloss(row['sign'])
    dest = _out / g / f"kaggle-{row['sequence_id']}.json"
    err = ''
    for k in range(6):
        try:
            path = _remote().extract(row['path'], _tmp)
            break
        except Exception as e:
            err = str(e)
            _zip = None
            time.sleep(3 * (k + 1))
    else:
        return 'fail', row['sequence_id'], err[:100]
    try:
        seq = convert_file(Path(path), DEFAULT_ASPECT)
    except Exception as e:
        seq, err = None, 'convert ' + str(e)[:80]
    finally:
        os.remove(path)
    if seq is None:
        return 'skip', row['sequence_id'], err
    dest.parent.mkdir(parents=True, exist_ok=True)
    rec = {'label': g, 'frames': [[round(v, 5) for v in f] for f in seq],
           'signer': f"kaggle-{row['participant_id']}", 'session': 'kaggle-asl-signs', 'language': 'ASL'}
    part = dest.with_suffix('.part')
    part.write_text(json.dumps(rec, separators=(',', ':')))
    part.rename(dest)
    return 'ok', row['sequence_id'], ''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='folder for the converted samples (<GLOSS>/<id>.json)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = args.out / 'train.csv'
    if not index.exists():
        from remotezip import RemoteZip
        RemoteZip(download_url()).extract('train.csv', str(args.out))
    rows = list(csv.DictReader(index.open()))
    skipped_f = args.out / 'skipped.txt'
    skipped = set(skipped_f.read_text().split()) if skipped_f.exists() else set()
    todo = [r for r in rows if r['sequence_id'] not in skipped
            and not (args.out / gloss(r['sign']) / f"kaggle-{r['sequence_id']}.json").exists()]
    print(time.strftime('%T'), 'recordings', len(rows), 'to do', len(todo), flush=True)

    stats = {'ok': 0, 'skip': 0, 'fail': 0}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(args.out), str(args.out))) as ex, \
            skipped_f.open('a') as sk:
        for i, (status, sid, err) in enumerate(ex.map(_work, todo, chunksize=16), 1):
            stats[status] += 1
            if status == 'skip':
                sk.write(sid + '\n')
                sk.flush()
            if status == 'fail' and stats['fail'] <= 20:
                print('FAIL', sid, err, flush=True)
            if i % 1000 == 0:
                print(time.strftime('%T'), i, len(todo), stats, flush=True)
    for d in args.out.glob('aslz-*'):
        shutil.rmtree(d, ignore_errors=True)
    print(time.strftime('%T'), 'DONE', stats, '(failed recordings are retried on the next run)', flush=True)


if __name__ == '__main__':
    main()
