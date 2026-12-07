"""Tiny JSON-file storage. Good enough for a prototype; swap for a database later.

Layout inside the data folder:
    phrase_packs.json
    signs/<GLOSS>.json              avatar animation for one sign
    dataset/<LABEL>/<id>.json       labelled training samples
    corrections/<id>.json           user corrections (only stored with consent)
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import GLOSS_PATTERN, ID_PATTERN
from .seed import DEFAULT_PACKS

_GLOSS = re.compile(GLOSS_PATTERN)
_ID = re.compile(ID_PATTERN)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._lock = threading.RLock()
        for sub in ("signs", "dataset", "corrections"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---- low level -------------------------------------------------------
    @staticmethod
    def _gloss(value: str) -> str:
        if not _GLOSS.fullmatch(value):
            raise ValueError("invalid gloss")
        return value

    @staticmethod
    def _id(value: str) -> str:
        if not (_ID.fullmatch(value) or re.fullmatch(r"^[0-9a-f]{32}$", value)):
            raise ValueError("invalid id")
        return value

    @staticmethod
    def _write(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: readers never see half a file

    @staticmethod
    def _read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    # ---- phrase packs ----------------------------------------------------
    @property
    def _packs_file(self) -> Path:
        return self.root / "phrase_packs.json"

    def list_packs(self) -> list[dict]:
        with self._lock:
            if not self._packs_file.exists():
                self._write(self._packs_file, DEFAULT_PACKS)
            return self._read(self._packs_file)

    def put_pack(self, pack: dict) -> None:
        with self._lock:
            packs = [p for p in self.list_packs() if p["id"] != pack["id"]]
            packs.append(pack)
            packs.sort(key=lambda p: p["name"].lower())
            self._write(self._packs_file, packs)

    def delete_pack(self, pack_id: str) -> bool:
        with self._lock:
            packs = self.list_packs()
            kept = [p for p in packs if p["id"] != pack_id]
            if len(kept) == len(packs):
                return False
            self._write(self._packs_file, kept)
            return True

    # ---- sign library ----------------------------------------------------
    def _sign_path(self, gloss: str) -> Path:
        return self.root / "signs" / f"{self._gloss(gloss)}.json"

    def list_signs(self) -> list[dict]:
        with self._lock:
            out = []
            for f in sorted((self.root / "signs").glob("*.json")):
                d = self._read(f)
                out.append({"gloss": d["gloss"], "frames": len(d["frames"]), "updatedAt": d.get("updatedAt")})
            return out

    def get_sign(self, gloss: str) -> Optional[dict]:
        with self._lock:
            p = self._sign_path(gloss)
            return self._read(p) if p.exists() else None

    def put_sign(self, gloss: str, frames: list) -> dict:
        with self._lock:
            data = {"gloss": gloss, "frames": frames, "updatedAt": now_iso()}
            self._write(self._sign_path(gloss), data)
            return data

    def delete_sign(self, gloss: str) -> bool:
        with self._lock:
            p = self._sign_path(gloss)
            if not p.exists():
                return False
            p.unlink()
            return True

    # ---- dataset ---------------------------------------------------------
    def add_sample(self, sample: dict) -> str:
        with self._lock:
            sid = uuid.uuid4().hex
            record = {**sample, "id": sid, "createdAt": now_iso()}
            self._write(self.root / "dataset" / self._gloss(sample["label"]) / f"{sid}.json", record)
            return sid

    def iter_samples(self) -> Iterator[dict]:
        for f in sorted((self.root / "dataset").glob("*/*.json")):
            yield self._read(f)

    def dataset_summary(self) -> dict:
        with self._lock:
            labels: dict[str, int] = {}
            for d in sorted((self.root / "dataset").iterdir()):
                if d.is_dir():
                    labels[d.name] = len(list(d.glob("*.json")))
            return {"total": sum(labels.values()), "labels": labels}

    # ---- corrections -----------------------------------------------------
    def _corr_path(self, cid: str) -> Path:
        return self.root / "corrections" / f"{self._id(cid)}.json"

    def add_correction(self, data: dict) -> str:
        with self._lock:
            cid = uuid.uuid4().hex
            self._write(self._corr_path(cid), {**data, "id": cid, "createdAt": now_iso(), "promoted": False})
            return cid

    def list_corrections(self) -> list[dict]:
        with self._lock:
            items = [self._read(f) for f in (self.root / "corrections").glob("*.json")]
            items.sort(key=lambda c: c["createdAt"], reverse=True)
            return items

    def get_correction(self, cid: str) -> Optional[dict]:
        with self._lock:
            p = self._corr_path(cid)
            return self._read(p) if p.exists() else None

    def update_correction(self, cid: str, data: dict) -> None:
        with self._lock:
            self._write(self._corr_path(cid), data)

    def delete_correction(self, cid: str) -> bool:
        with self._lock:
            p = self._corr_path(cid)
            if not p.exists():
                return False
            p.unlink()
            return True
