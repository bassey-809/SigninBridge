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


# ------------------------------------------------------------- signs -> English
class FakeSentences:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def build(self, glosses):
        from app.sentence import SentenceError
        self.calls.append(glosses)
        if self.fail:
            raise SentenceError("boom")
        return "Where is the pain?"


def test_sentence_unavailable_without_service(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=None))
    assert c.get("/api/health").json()["aiSentences"] is False
    assert c.post("/api/sentence", json={"glosses": ["PAIN", "WHERE"]}).status_code == 503


def test_sentence_uses_service_and_validates(tmp_path):
    fake = FakeSentences()
    c = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=fake))
    assert c.get("/api/health").json()["aiSentences"] is True
    r = c.post("/api/sentence", json={"glosses": ["PAIN", "WHERE"]})
    assert r.status_code == 200 and r.json() == {"text": "Where is the pain?", "source": "ai", "provider": "AI"}
    assert fake.calls == [["PAIN", "WHERE"]]
    assert c.post("/api/sentence", json={"glosses": []}).status_code == 422
    assert c.post("/api/sentence", json={"glosses": ["hello there"]}).status_code == 422


def test_sentence_service_failure_is_502(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=FakeSentences(fail=True)))
    assert c.post("/api/sentence", json={"glosses": ["HELP"]}).status_code == 502


def test_claude_service_request_shape():
    """The real SDK builds the request (no network: a mock transport answers)."""
    import json
    anthropic = pytest.importorskip("anthropic")
    import httpx2
    from app.sentence import ClaudeSentenceService, SentenceError

    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        stop = seen.get("stop", "end_turn")
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": "Where is the pain?"}], "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}})

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    svc = ClaudeSentenceService(client=client)
    assert svc.build(["PAIN", "WHERE"]) == "Where is the pain?"
    assert seen["body"]["messages"] == [{"role": "user", "content": "Signs: PAIN WHERE"}]
    assert seen["body"]["fallbacks"] == "default"
    seen["stop"] = "refusal"
    with pytest.raises(SentenceError):
        svc.build(["PAIN"])


def test_sentence_rate_limit(tmp_path, monkeypatch):
    from app import routes
    monkeypatch.setenv("SIGNBRIDGE_SENTENCE_RATE", "2")
    routes._recent.clear()
    c = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=FakeSentences()))
    codes = [c.post("/api/sentence", json={"glosses": ["HELP"]}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    routes._recent.clear()


def test_vercel_uses_tmp_data_dir(monkeypatch):
    from app.config import default_data_dir
    monkeypatch.delenv("SIGNBRIDGE_DATA", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    assert str(default_data_dir()).startswith("/tmp/")


# ------------------------------------------------------------- Gemini (real SDK, mock HTTP: no network)
def _gemini(handler):
    genai = pytest.importorskip("google.genai")
    import httpx2
    from google.genai import types
    from app.sentence import GeminiSentenceService
    client = genai.Client(api_key="test", http_options=types.HttpOptions(
        httpx_client=httpx2.Client(transport=httpx2.MockTransport(handler))))
    return GeminiSentenceService(client=client)


def _gemini_answer(text):
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}


def test_gemini_request_and_answer():
    import json
    import httpx2
    seen = {}

    def handler(req):
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx2.Response(200, json=_gemini_answer('"Where is the pain?"\n'))

    svc = _gemini(handler)
    assert svc.build(["PAIN", "WHERE"]) == "Where is the pain?"
    assert "models/gemini-flash-latest:generateContent" in seen["url"]
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "Signs: PAIN WHERE"
    assert "sign-language recogniser" in seen["body"]["systemInstruction"]["parts"][0]["text"]


def test_gemini_retired_model_falls_back_to_current_flash():
    import httpx2
    calls = []

    def handler(req):
        url = str(req.url)
        calls.append(url)
        if req.method == "GET":
            return httpx2.Response(200, json={"models": [
                {"name": "models/gemini-9-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-9-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/embedding-1", "supportedGenerationMethods": ["embedContent"]}]})
        if "gemini-flash-latest" in url:
            return httpx2.Response(404, json={"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}})
        return httpx2.Response(200, json=_gemini_answer("I need help."))

    svc = _gemini(handler)
    assert svc.build(["HELP"]) == "I need help."
    assert svc.model == "gemini-9-flash"
    assert "models/gemini-9-flash:generateContent" in calls[-1]


@pytest.mark.parametrize("status,message", [(403, "invalid"), (429, "limit")])
def test_gemini_errors_become_sentence_errors(status, message):
    import httpx2
    from app.sentence import SentenceError

    def handler(req):
        return httpx2.Response(status, json={"error": {"code": status, "message": "x", "status": "ERR"}})

    with pytest.raises(SentenceError, match=message):
        _gemini(handler).build(["HELP"])


def test_gemini_blocked_prompt():
    import httpx2
    from app.sentence import SentenceError

    def handler(req):
        return httpx2.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    with pytest.raises(SentenceError, match="blocked"):
        _gemini(handler).build(["HELP"])


def test_provider_choice(monkeypatch):
    from app import sentence
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "GEMINI_API_KEY", "GOOGLE_API_KEY",
              "SIGNBRIDGE_LLM", "SIGNBRIDGE_LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sentence.os.path, "isdir", lambda p: False)   # ignore any local `ant` profile
    assert sentence.default_sentence_service() is None
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert sentence.default_sentence_service().name == "Gemini"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert sentence.default_sentence_service().name == "Claude"          # auto prefers Claude when both exist
    monkeypatch.setenv("SIGNBRIDGE_LLM_PROVIDER", "gemini")
    assert sentence.default_sentence_service().name == "Gemini"
    monkeypatch.setenv("SIGNBRIDGE_LLM_PROVIDER", "off")
    assert sentence.default_sentence_service() is None


# ------------------------------------------------------------- English -> sign gloss
class FakeGloss(FakeSentences):
    def gloss(self, text, motion, card):
        from app.sentence import SentenceError
        self.calls.append((text, motion, card))
        if self.fail:
            raise SentenceError("boom")
        return [{"gloss": "PAIN", "known": True}, {"gloss": "WHERE", "known": True}]


def test_parse_gloss_keeps_only_listed_signs():
    from app.sentence import SentenceError, parse_gloss
    motion, card = ["DOCTOR", "PAIN", "WHERE"], ["TAKE", "NOT"]
    assert parse_gloss("DOCTOR, take #Ann PAIN WHERE?\nexplanation", motion, card) == [
        {"gloss": "DOCTOR", "known": True}, {"gloss": "TAKE", "known": True},
        {"gloss": "ANN", "known": False}, {"gloss": "PAIN", "known": True}, {"gloss": "WHERE", "known": True}]
    # an invented sign is never shown as a sign: it is fingerspelled, letters and digits only
    assert parse_gloss("SURGEON-X", motion, card) == [{"gloss": "SURGEONX", "known": False}]
    # "#" forces fingerspelling even for a listed word
    assert parse_gloss("#PAIN", motion, card) == [{"gloss": "PAIN", "known": False}]
    assert len(parse_gloss(" ".join(["PAIN"] * 50), motion, card)) == 30
    with pytest.raises(SentenceError):
        parse_gloss("  \n ?! ", motion, card)


def test_gloss_endpoint(tmp_path):
    fake = FakeGloss()
    c = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=fake))
    r = c.post("/api/gloss", json={"text": " Where does it hurt? ", "motion": ["PAIN", "WHERE", "PAIN", "FS-A", "bad word"],
                                    "card": ["TAKE"]})
    assert r.status_code == 200
    assert r.json() == {"tokens": [{"gloss": "PAIN", "known": True}, {"gloss": "WHERE", "known": True}],
                        "source": "ai", "provider": "AI"}
    assert fake.calls == [("Where does it hurt?", ["PAIN", "WHERE"], ["TAKE"])]   # deduplicated, letters and bad names dropped
    assert c.post("/api/gloss", json={"text": ""}).status_code == 422
    assert c.post("/api/gloss", json={"text": "x" * 501}).status_code == 422
    c2 = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=FakeGloss(fail=True)))
    assert c2.post("/api/gloss", json={"text": "hello"}).status_code == 502
    c3 = TestClient(create_app(data_dir=tmp_path, admin_token=None, sentence_service=None))
    assert c3.post("/api/gloss", json={"text": "hello"}).status_code == 503


def test_gemini_gloss_request_and_answer():
    import json
    import httpx2
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx2.Response(200, json=_gemini_answer("PAIN WHERE"))

    tokens = _gemini(handler).gloss("Where does it hurt?", ["PAIN", "WHERE"], ["TAKE"])
    assert tokens == [{"gloss": "PAIN", "known": True}, {"gloss": "WHERE", "known": True}]
    user = seen["body"]["contents"][0]["parts"][0]["text"]
    assert "MOTION: PAIN WHERE" in user and "CARD: TAKE" in user and user.endswith("Sentence: Where does it hurt?")
    assert "signing avatar" in seen["body"]["systemInstruction"]["parts"][0]["text"]
