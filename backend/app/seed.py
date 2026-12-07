"""Starter phrase packs, written to data/phrase_packs.json the first time the server runs.

side = "staff"  -> said by the hearing person; the avatar signs it.
side = "signer" -> said by the Deaf user; the phrase is read aloud.

NOTE: the gloss lines are reasonable English-to-ASL-style glosses written for a prototype.
They MUST be reviewed by a fluent Deaf signer or certified interpreter before real use.
Keep frontend/src/lib/defaultPacks.ts in sync (it is the offline fallback copy).
"""
from __future__ import annotations


def _p(pid: str, text: str, gloss: str, side: str = "staff") -> dict:
    return {"id": pid, "text": text, "gloss": gloss, "side": side}


DEFAULT_PACKS: list[dict] = [
    {
        "id": "hospital",
        "name": "Hospital",
        "phrases": [
            _p("h-pain-where", "Where is the pain?", "PAIN WHERE"),
            _p("h-allergies", "Do you have allergies?", "YOU ALLERGY HAVE"),
            _p("h-medicine", "Please take this medicine twice a day", "MEDICINE TAKE DAY TWO-TIMES"),
            _p("h-doctor-now", "The doctor will see you now", "NOW DOCTOR SEE YOU"),
            _p("h-understand", "Do you understand?", "YOU UNDERSTAND"),
            _p("h-wait", "Please wait here", "PLEASE WAIT HERE"),
            _p("h-name", "What is your name?", "YOUR NAME WHAT"),
            _p("s-need-doctor", "I need a doctor", "ME NEED DOCTOR", "signer"),
            _p("s-in-pain", "I am in pain", "ME PAIN", "signer"),
            _p("s-allergy", "I have an allergy", "ME ALLERGY HAVE", "signer"),
            _p("s-repeat", "Please repeat that", "PLEASE AGAIN", "signer"),
            _p("s-interpreter", "I am Deaf. I need an interpreter", "ME DEAF ME NEED INTERPRETER", "signer"),
        ],
    },
    {
        "id": "bank",
        "name": "Bank",
        "phrases": [
            _p("b-help", "How can I help you?", "ME HELP YOU HOW"),
            _p("b-sign-here", "Please sign here", "PLEASE SIGN HERE"),
            _p("b-id", "Please show your ID", "YOUR ID SHOW PLEASE"),
            _p("b-wait", "Please wait a moment", "PLEASE WAIT"),
            _p("b-understand", "Do you understand?", "YOU UNDERSTAND"),
            _p("s-open-account", "I want to open an account", "ME WANT OPEN ACCOUNT", "signer"),
            _p("s-withdraw", "I want to withdraw money", "ME WANT MONEY TAKE-OUT", "signer"),
            _p("s-deposit", "I want to deposit money", "ME WANT MONEY PUT-IN", "signer"),
            _p("s-need-help", "I need help", "ME NEED HELP", "signer"),
            _p("s-interpreter", "I am Deaf. I need an interpreter", "ME DEAF ME NEED INTERPRETER", "signer"),
        ],
    },
]
