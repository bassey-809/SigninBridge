"""Backend tests. Run from backend/:  pytest -q"""
import pytest
from fastapi.testclient import TestClient

from app.config import FEATURE_DIM, SEQ_LEN
from app.main import create_app


def frames(fill: float = 0.1):
    return [[fill] * FEATURE_DIM for _ in range(SEQ_LEN)]


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(data_dir=tmp_path, admin_token=None))


@pytest.fixture()
def locked(tmp_path):
    return TestClient(create_app(data_dir=tmp_path, admin_token="secret"))


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_default_packs_are_seeded(client):
    packs = client.get("/api/phrase-packs").json()
    assert {p["id"] for p in packs} >= {"hospital", "bank"}


def test_pack_crud(client):
    pack = {"id": "pharmacy", "name": "Pharmacy", "phrases": [{"id": "p1", "text": "Hello", "gloss": "HELLO", "side": "staff"}]}
    assert client.put("/api/phrase-packs/pharmacy", json=pack).status_code == 200
    assert any(p["id"] == "pharmacy" for p in client.get("/api/phrase-packs").json())
    assert client.delete("/api/phrase-packs/pharmacy").status_code == 204
    assert client.delete("/api/phrase-packs/pharmacy").status_code == 404


def test_pack_id_mismatch_and_bad_id(client):
    pack = {"id": "a", "name": "A", "phrases": []}
    assert client.put("/api/phrase-packs/b", json=pack).status_code == 400
    assert client.put("/api/phrase-packs/..%2Fetc", json=pack).status_code in (404, 422)


def test_admin_token_protects_writes(locked):
    pack = {"id": "x", "name": "X", "phrases": []}
    assert locked.put("/api/phrase-packs/x", json=pack).status_code == 401
    assert locked.put("/api/phrase-packs/x", json=pack, headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert locked.put("/api/phrase-packs/x", json=pack, headers={"X-Admin-Token": "secret"}).status_code == 200
    assert locked.get("/api/phrase-packs").status_code == 200  # reading stays public


def test_sign_library(client):
    assert client.put("/api/signs/PAIN", json={"frames": frames()}).status_code == 200
    assert client.get("/api/signs").json()[0]["gloss"] == "PAIN"
    assert len(client.get("/api/signs/PAIN").json()["frames"]) == SEQ_LEN
    assert client.get("/api/signs/MISSING").status_code == 404
    assert client.put("/api/signs/pain", json={"frames": frames()}).status_code == 422  # lowercase gloss rejected
    assert client.delete("/api/signs/PAIN").status_code == 204


def test_frames_shape_is_validated(client):
    assert client.put("/api/signs/PAIN", json={"frames": frames()[:5]}).status_code == 422
    bad = frames()
    bad[0] = bad[0][:10]
    assert client.put("/api/signs/PAIN", json={"frames": bad}).status_code == 422


def test_dataset_samples_and_summary(client):
    for _ in range(2):
        r = client.post("/api/dataset/samples", json={"label": "HELP", "frames": frames(), "signer": "me", "session": "s1"})
        assert r.status_code == 201
    summary = client.get("/api/dataset/summary").json()
    assert summary == {"total": 2, "labels": {"HELP": 2}}
    assert len(client.get("/api/dataset/export").json()["samples"]) == 2


def test_corrections_need_consent(client):
    body = {"predicted": "YES", "corrected": "NO", "confidence": 0.5, "consent": False, "frames": frames()}
    assert client.post("/api/corrections", json=body).status_code == 400
    assert client.get("/api/corrections").json() == []


def test_corrections_flow_and_promote(client):
    body = {"predicted": "YES", "corrected": "NO", "confidence": 0.5, "consent": True, "frames": frames()}
    cid = client.post("/api/corrections", json=body).json()["id"]
    listed = client.get("/api/corrections").json()
    assert listed[0]["hasFrames"] is True and "frames" not in listed[0] and "consent" not in listed[0]
    assert client.post(f"/api/corrections/{cid}/promote").status_code == 200
    assert client.post(f"/api/corrections/{cid}/promote").status_code == 409
    assert client.get("/api/dataset/summary").json()["labels"] == {"NO": 1}
    assert client.delete(f"/api/corrections/{cid}").status_code == 204
