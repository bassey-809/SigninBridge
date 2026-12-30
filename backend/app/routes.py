"""All HTTP endpoints. Mounted under /api by main.py.

Public (no token needed):  read phrase packs, read signs, add dataset samples, add corrections (with consent)
Admin  (token if set):     change packs/signs, list/delete/promote corrections, export dataset
"""
from __future__ import annotations

import secrets
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi import Path as PathParam

from .config import GLOSS_PATTERN, ID_PATTERN
from .models import CorrectionIn, GlossIn, PhrasePack, SampleIn, SentenceIn, SignIn
from .sentence import SentenceError
from .config import sentence_rate_limit
import time
from collections import defaultdict, deque
from .storage import Store

router = APIRouter()


def get_store(request: Request) -> Store:
    return request.app.state.store


def require_admin(request: Request, x_admin_token: Optional[str] = Header(default=None)) -> None:
    """If SIGNBRIDGE_ADMIN_TOKEN is set, writes must send the same value in X-Admin-Token."""
    expected: Optional[str] = request.app.state.admin_token
    if expected and not secrets.compare_digest(x_admin_token or "", expected):
        raise HTTPException(status_code=401, detail="Admin token required")


Gloss = PathParam(pattern=GLOSS_PATTERN)
Ident = PathParam(pattern=ID_PATTERN)
HexId = PathParam(pattern=r"^[0-9a-f]{32}$")


@router.get("/health")
def health(request: Request):
    return {"status": "ok", "adminProtected": bool(request.app.state.admin_token),
            "aiSentences": request.app.state.sentence is not None,
            "aiProvider": getattr(request.app.state.sentence, "name", None)}


# ------------------------------------------------------------- signs -> English
_recent: dict[str, deque] = defaultdict(deque)


def _check_rate(request: Request) -> None:
    """The endpoint spends the server's API credit, so limit each visitor (per server instance)."""
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now, q = time.monotonic(), _recent[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= sentence_rate_limit():
        raise HTTPException(status_code=429, detail="Too many sentence requests, wait a minute")
    q.append(now)


@router.post("/sentence")
def make_sentence(body: SentenceIn, request: Request):
    """Recognised gloss words -> one English sentence (Gemini or Claude). 503 = not configured; the app then uses its own rules."""
    service = request.app.state.sentence
    _check_rate(request)
    if service is None:
        raise HTTPException(status_code=503, detail="AI sentences are not configured on this server")
    try:
        return {"text": service.build(body.glosses), "source": "ai", "provider": getattr(service, "name", "AI")}
    except SentenceError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/gloss")
def make_gloss(body: GlossIn, request: Request):
    """Staff English -> ASL gloss using only the signs the app has (unknown words are fingerspelled).
    503 = not configured; the app then uses its own rules."""
    service = request.app.state.sentence
    _check_rate(request)
    if service is None:
        raise HTTPException(status_code=503, detail="AI translation is not configured on this server")
    try:
        tokens = service.gloss(body.text.strip(), body.motion, body.card)
    except SentenceError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return {"tokens": tokens, "source": "ai", "provider": getattr(service, "name", "AI")}


# ---------------------------------------------------------------- phrase packs
@router.get("/phrase-packs")
def list_packs(store: Store = Depends(get_store)):
    return store.list_packs()


@router.put("/phrase-packs/{pack_id}", dependencies=[Depends(require_admin)])
def put_pack(pack: PhrasePack, pack_id: str = Ident, store: Store = Depends(get_store)):
    if pack.id != pack_id:
        raise HTTPException(status_code=400, detail="Pack id in URL and body differ")
    ids = [p.id for p in pack.phrases]
    if len(ids) != len(set(ids)):
        raise HTTPException(status_code=400, detail="Duplicate phrase ids in pack")
    store.put_pack(pack.model_dump())
    return pack


@router.delete("/phrase-packs/{pack_id}", status_code=204, dependencies=[Depends(require_admin)])
def delete_pack(pack_id: str = Ident, store: Store = Depends(get_store)):
    if not store.delete_pack(pack_id):
        raise HTTPException(status_code=404, detail="Pack not found")


# ------------------------------------------------------------------ sign library
@router.get("/signs")
def list_signs(store: Store = Depends(get_store)):
    return store.list_signs()


@router.get("/signs/{gloss}")
def get_sign(gloss: str = Gloss, store: Store = Depends(get_store)):
    sign = store.get_sign(gloss)
    if sign is None:
        raise HTTPException(status_code=404, detail="Sign not found")
    return sign


@router.put("/signs/{gloss}", dependencies=[Depends(require_admin)])
def put_sign(body: SignIn, gloss: str = Gloss, store: Store = Depends(get_store)):
    return store.put_sign(gloss, body.frames)


@router.delete("/signs/{gloss}", status_code=204, dependencies=[Depends(require_admin)])
def delete_sign(gloss: str = Gloss, store: Store = Depends(get_store)):
    if not store.delete_sign(gloss):
        raise HTTPException(status_code=404, detail="Sign not found")


# --------------------------------------------------------------------- dataset
@router.post("/dataset/samples", status_code=201)
def add_sample(sample: SampleIn, store: Store = Depends(get_store)):
    return {"id": store.add_sample(sample.model_dump())}


@router.get("/dataset/summary")
def dataset_summary(store: Store = Depends(get_store)):
    return store.dataset_summary()


@router.get("/dataset/export", dependencies=[Depends(require_admin)])
def dataset_export(store: Store = Depends(get_store)):
    return {"samples": list(store.iter_samples())}


# ----------------------------------------------------------------- corrections
@router.post("/corrections", status_code=201)
def add_correction(body: CorrectionIn, store: Store = Depends(get_store)):
    if not body.consent:
        # Privacy rule: nothing is stored unless the user explicitly agreed.
        raise HTTPException(status_code=400, detail="Consent is required to store a correction")
    data = body.model_dump()
    data.pop("consent")
    return {"id": store.add_correction(data)}


@router.get("/corrections", dependencies=[Depends(require_admin)])
def list_corrections(store: Store = Depends(get_store)):
    out = []
    for c in store.list_corrections():
        out.append({**{k: v for k, v in c.items() if k != "frames"}, "hasFrames": bool(c.get("frames"))})
    return out


@router.delete("/corrections/{cid}", status_code=204, dependencies=[Depends(require_admin)])
def delete_correction(cid: str = HexId, store: Store = Depends(get_store)):
    if not store.delete_correction(cid):
        raise HTTPException(status_code=404, detail="Correction not found")


@router.post("/corrections/{cid}/promote", dependencies=[Depends(require_admin)])
def promote_correction(cid: str = HexId, store: Store = Depends(get_store)):
    """Turn a correction into a labelled training sample (admin has reviewed it)."""
    c = store.get_correction(cid)
    if c is None:
        raise HTTPException(status_code=404, detail="Correction not found")
    if not c.get("frames"):
        raise HTTPException(status_code=400, detail="This correction has no recorded motion")
    if c.get("promoted"):
        raise HTTPException(status_code=409, detail="Already promoted")
    sid = store.add_sample(
        {"label": c["corrected"], "frames": c["frames"], "signer": "correction", "session": "corrections", "language": "ASL"}
    )
    c["promoted"] = True
    store.update_correction(cid, c)
    return {"sampleId": sid}
