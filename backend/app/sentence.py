"""AI wording in both directions, with Gemini or Claude:

    build(glosses)       recognised sign words (ASL gloss) -> one natural English sentence
    gloss(text, signs)   a staff member's English sentence -> ASL gloss, using only signs the app has

Only words are sent (gloss words, or the staff member's typed/spoken sentence); never video or landmarks.
Two providers are supported; the server uses whichever it has credentials for:

    Gemini (Google)   GEMINI_API_KEY or GOOGLE_API_KEY   free tier available from Google AI Studio
    Claude (Anthropic) ANTHROPIC_API_KEY, or an `ant auth login` profile

Without credentials the endpoint answers 503 and the browser uses its offline grammar rules.

    SIGNBRIDGE_LLM_PROVIDER  auto (default) | gemini | anthropic | off
                             auto = Claude if Anthropic credentials exist, else Gemini if a Google key exists
    SIGNBRIDGE_LLM_MODEL     Claude model id   (default claude-opus-5-6)
    SIGNBRIDGE_GEMINI_MODEL  Gemini model id   (default gemini-flash-latest, Google's alias for its current Flash model)
    SIGNBRIDGE_LLM=off       legacy switch, same as SIGNBRIDGE_LLM_PROVIDER=off
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Protocol

log = logging.getLogger("signbridge.sentence")

DEFAULT_MODEL = "claude-opus-5-6"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

SYSTEM_PROMPT = """You turn the output of a sign-language recogniser into what the signer meant.

Context: a Deaf person signs American Sign Language (ASL) to hearing staff at a hospital or a bank.
A recogniser turns each sign into an English gloss word, in ASL order (ASL often puts question words
such as WHERE or WHAT last, and drops small words like "is" and "the"). Words starting with FS- are
fingerspelled letters that spell a name or word together (FS-A FS-N FS-N = "Ann").

Write the one short English sentence the signer most likely meant, in the first person, as they would
say it to the staff member. Rules:
- Use only the meaning in the signs. Do not add facts, symptoms, numbers, names or politeness that
  the signs do not contain.
- If the signs are ambiguous, prefer the simplest reading.
- Reply with the sentence only: no quotes, no explanation."""


GLOSS_PROMPT = """You translate what hearing staff at a hospital or bank say into American Sign Language
(ASL) gloss for a signing avatar that can only perform the signs it has.

You get the English sentence and two lists of sign names:
- MOTION: signs the avatar performs with real recorded motion. Prefer these.
- CARD: other signs the app knows; each is shown as a word card.

Rules:
- Use ASL order: time words first, topic or object before the comment, question words (WHERE, WHAT,
  WHO, WHEN, WHY, HOW) at the end. Drop words ASL does not sign (is, the, a, to, please, ...).
- Use only sign names from the two lists, spelled exactly as listed. When a word is not listed, use a
  listed sign with the same meaning (physician -> DOCTOR, ache -> PAIN, cash -> MONEY). If no listed
  sign carries the meaning and the word matters, or it is a name, write it with # in front so the
  avatar fingerspells it (#ANN). Leave out words that do not change the meaning.
- Keep the full meaning, including negation (NOT), numbers and times. Do not add anything.
- Reply with the gloss only, on one line, separated by spaces: no explanation."""

MAX_GLOSS_TOKENS = 30


class SentenceError(Exception):
    """The sentence could not be produced; the client should fall back to its own rules."""


class SentenceService(Protocol):
    name: str

    def build(self, glosses: list[str]) -> str: ...

    def gloss(self, text: str, motion: list[str], card: list[str]) -> list[dict]: ...


def _clean(text: Optional[str]) -> str:
    """First line of the reply, without surrounding quotes, at most 300 characters."""
    text = (text or "").strip().strip('"').strip()
    if not text:
        raise SentenceError("Empty reply")
    return text.splitlines()[0][:300]


def _user_message(glosses: list[str]) -> str:
    return "Signs: " + " ".join(glosses)


def _gloss_message(text: str, motion: list[str], card: list[str]) -> str:
    return f"MOTION: {' '.join(motion) or '(none)'}\nCARD: {' '.join(card) or '(none)'}\n\nSentence: {text}"


def parse_gloss(reply: Optional[str], motion: list[str], card: list[str]) -> list[dict]:
    """Model reply -> [{gloss, known}]. Only listed signs count as known; anything else is fingerspelled
    (letters and digits only), so the avatar never shows an invented sign."""
    import re
    allowed = set(motion) | set(card)
    line = next((ln for ln in (reply or "").splitlines() if ln.strip()), "")
    tokens: list[dict] = []
    for raw in line.replace(",", " ").split():
        word = raw.strip(".!?;:\"'()[]").upper()
        spelled = word.startswith("#")
        word = word.lstrip("#")
        if not spelled and word in allowed:
            tokens.append({"gloss": word, "known": True})
            continue
        letters = re.sub(r"[^A-Z0-9]", "", word)[:20]
        if letters:
            tokens.append({"gloss": letters, "known": False})
    if not tokens:
        raise SentenceError("Empty translation")
    return tokens[:MAX_GLOSS_TOKENS]


# --------------------------------------------------------------------------------------------- Claude
class ClaudeSentenceService:
    name = "Claude"

    def __init__(self, model: Optional[str] = None, client=None):
        import anthropic

        self._anthropic = anthropic
        self.model = model or os.environ.get("SIGNBRIDGE_LLM_MODEL") or DEFAULT_MODEL
        # Zero-argument client: reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic(timeout=20.0, max_retries=1)

    def build(self, glosses: list[str]) -> str:
        return _clean(self._ask(SYSTEM_PROMPT, _user_message(glosses)))

    def gloss(self, text: str, motion: list[str], card: list[str]) -> list[dict]:
        return parse_gloss(self._ask(GLOSS_PROMPT, _gloss_message(text, motion, card)), motion, card)

    def _ask(self, system: str, user: str) -> str:
        a = self._anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=1024,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                 # if this model declines, the API retries on a fallback model
                output_config={"effort": "low"},     # a short, simple task: low effort keeps it fast and cheap
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except a.AuthenticationError as e:
            raise SentenceError("The server's Anthropic credentials are invalid") from e
        except a.RateLimitError as e:
            raise SentenceError("Rate limited, try again shortly") from e
        except a.APIStatusError as e:
            raise SentenceError(f"Claude API error {e.status_code}") from e
        except a.APIConnectionError as e:
            raise SentenceError("Could not reach the Claude API") from e

        if response.stop_reason in ("refusal", "max_tokens"):
            raise SentenceError(f"No answer (stop reason: {response.stop_reason})")
        return "".join(b.text for b in response.content if b.type == "text")


# --------------------------------------------------------------------------------------------- Gemini
class GeminiSentenceService:
    name = "Gemini"

    def __init__(self, model: Optional[str] = None, client=None):
        from google import genai
        from google.genai import errors, types

        self._errors, self._types = errors, types
        self.model = model or os.environ.get("SIGNBRIDGE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        # Reads GOOGLE_API_KEY or GEMINI_API_KEY from the environment.
        self.client = client or genai.Client(http_options=types.HttpOptions(timeout=20_000))
        self._resolved = False

    def _fallback_model(self) -> Optional[str]:
        """If the configured model id is unknown (Google retires ids), pick a current Flash model."""
        try:
            names = [m.name for m in self.client.models.list()
                     if "generateContent" in (m.supported_actions or []) and "flash" in (m.name or "")]
        except Exception:  # noqa: BLE001 - listing is best effort
            return None
        stable = [n for n in names if not any(x in n for x in ("preview", "exp", "lite", "image", "tts", "audio", "live"))]
        pick = sorted(stable or names)[-1] if (stable or names) else None
        return pick.removeprefix("models/") if pick else None

    def _generate(self, system: str, user: str):
        return self.client.models.generate_content(
            model=self.model,
            contents=user,
            config=self._types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=1024,   # room for any internal reasoning plus a one-line answer
            ),
        )

    def build(self, glosses: list[str]) -> str:
        return _clean(self._ask(SYSTEM_PROMPT, _user_message(glosses)))

    def gloss(self, text: str, motion: list[str], card: list[str]) -> list[dict]:
        return parse_gloss(self._ask(GLOSS_PROMPT, _gloss_message(text, motion, card)), motion, card)

    def _ask(self, system: str, user: str) -> str:
        err = self._errors
        try:
            try:
                response = self._generate(system, user)
            except err.ClientError as e:
                if e.code != 404 or self._resolved:
                    raise
                replacement = self._fallback_model()
                self._resolved = True
                if not replacement or replacement == self.model:
                    raise
                log.warning("Gemini model %s not found; using %s", self.model, replacement)
                self.model = replacement
                response = self._generate(system, user)
        except err.ClientError as e:
            if e.code in (401, 403) or (e.code == 400 and "API key" in str(e)):
                raise SentenceError("The server's Gemini API key is invalid") from e
            if e.code == 429:
                raise SentenceError("Gemini free-tier limit reached, try again shortly") from e
            raise SentenceError(f"Gemini API error {e.code}") from e
        except err.ServerError as e:
            raise SentenceError(f"Gemini server error {e.code}") from e
        except err.APIError as e:
            raise SentenceError(f"Gemini API error {e.code}") from e
        except Exception as e:  # noqa: BLE001 - network failures arrive as transport exceptions
            raise SentenceError("Could not reach the Gemini API") from e

        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise SentenceError(f"Gemini blocked the request ({feedback.block_reason})")
        try:
            text = response.text
        except Exception:  # noqa: BLE001 - .text raises when no candidate has text
            text = None
        return text or ""


# --------------------------------------------------------------------------------------------- choice
def _has_anthropic_credentials() -> bool:
    if any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
        return True
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))


def _has_gemini_credentials() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _make(provider: str) -> Optional[SentenceService]:
    try:
        return ClaudeSentenceService() if provider == "anthropic" else GeminiSentenceService()
    except ImportError:
        log.warning("The SDK for %s is not installed: AI sentences unavailable", provider)
    except Exception as e:  # noqa: BLE001 - a bad key format etc. must not stop the server starting
        log.warning("Could not set up %s: %s", provider, e)
    return None


def default_sentence_service() -> Optional[SentenceService]:
    """The AI service this server can use, or None (the app then uses its offline rules)."""
    provider = os.environ.get("SIGNBRIDGE_LLM_PROVIDER", "auto").strip().lower()
    if provider == "off" or os.environ.get("SIGNBRIDGE_LLM", "").lower() == "off":
        return None
    if provider in ("anthropic", "claude"):
        return _make("anthropic") if _has_anthropic_credentials() else None
    if provider in ("gemini", "google"):
        return _make("gemini") if _has_gemini_credentials() else None
    # auto
    if _has_anthropic_credentials():
        return _make("anthropic")
    if _has_gemini_credentials():
        return _make("gemini")
    log.info("No AI credentials: AI sentences unavailable (the app uses its offline rules)")
    return None
