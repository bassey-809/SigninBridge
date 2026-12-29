"""Turn recognised sign words (ASL gloss) into one natural English sentence with Claude.

Only the gloss words are sent (e.g. ["PAIN", "WHERE"]); never video, landmarks or names.
Needs credentials on the server: ANTHROPIC_API_KEY, or an `ant auth login` profile.
Without them the endpoint answers 503 and the browser uses its offline rules instead.

    SIGNBRIDGE_LLM_MODEL    model id (default claude-opus-5-6)
    SIGNBRIDGE_LLM          set to "off" to disable the feature entirely
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Protocol

log = logging.getLogger("signbridge.sentence")

DEFAULT_MODEL = "claude-opus-5-6"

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


class SentenceError(Exception):
    """The sentence could not be produced; the client should fall back to its own rules."""


class SentenceService(Protocol):
    def build(self, glosses: list[str]) -> str: ...


class ClaudeSentenceService:
    def __init__(self, model: Optional[str] = None, client=None):
        import anthropic

        self._anthropic = anthropic
        self.model = model or os.environ.get("SIGNBRIDGE_LLM_MODEL") or DEFAULT_MODEL
        # Zero-argument client: reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic(timeout=20.0, max_retries=1)

    def build(self, glosses: list[str]) -> str:
        a = self._anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=1024,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                 # if this model declines, the API retries on a fallback model
                output_config={"effort": "low"},     # a short, simple task: low effort keeps it fast and cheap
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": "Signs: " + " ".join(glosses)}],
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
            raise SentenceError(f"No sentence (stop reason: {response.stop_reason})")
        text = "".join(b.text for b in response.content if b.type == "text").strip().strip('"').strip()
        if not text:
            raise SentenceError("Empty reply")
        return text.splitlines()[0][:300]


def default_sentence_service() -> Optional[SentenceService]:
    """A Claude-backed service when credentials exist, else None (feature reported as unavailable)."""
    if os.environ.get("SIGNBRIDGE_LLM", "").lower() == "off":
        return None
    try:
        import anthropic  # noqa: F401
    except ImportError:
        log.info("anthropic package not installed: AI sentences unavailable")
        return None
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"))
    has_profile = os.path.isdir(os.path.expanduser("~/.config/anthropic"))
    if not (has_key or has_profile):
        log.info("No Anthropic credentials: AI sentences unavailable (the app uses its offline rules)")
        return None
    return ClaudeSentenceService()
