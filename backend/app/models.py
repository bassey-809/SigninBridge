"""Request/response schemas (Pydantic v2). They double as input validation."""
from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import FEATURE_DIM, GLOSS_PATTERN, ID_PATTERN, SEQ_LEN

Frames = list[list[float]]


def check_frames(frames: Frames) -> Frames:
    """A recorded sign must be exactly SEQ_LEN frames of FEATURE_DIM finite numbers."""
    if len(frames) != SEQ_LEN:
        raise ValueError(f"frames must contain exactly {SEQ_LEN} frames, got {len(frames)}")
    for i, frame in enumerate(frames):
        if len(frame) != FEATURE_DIM:
            raise ValueError(f"frame {i} must have {FEATURE_DIM} values, got {len(frame)}")
        if not all(math.isfinite(v) for v in frame):
            raise ValueError(f"frame {i} contains NaN or infinity")
    return frames


class Phrase(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1, max_length=300)
    gloss: str = Field(min_length=1, max_length=300)
    side: Literal["staff", "signer"] = "staff"


class PhrasePack(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1, max_length=80)
    phrases: list[Phrase] = Field(default_factory=list, max_length=200)


class SignIn(BaseModel):
    """Avatar animation for one sign in the sign motion library."""
    frames: Frames

    @field_validator("frames")
    @classmethod
    def _frames(cls, v: Frames) -> Frames:
        return check_frames(v)


class SampleIn(BaseModel):
    """One labelled training example recorded with the data-collection tool."""
    label: str = Field(pattern=GLOSS_PATTERN)
    frames: Frames
    signer: Optional[str] = Field(default=None, max_length=40)
    session: Optional[str] = Field(default=None, max_length=40)
    language: str = Field(default="ASL", max_length=20)

    @field_validator("frames")
    @classmethod
    def _frames(cls, v: Frames) -> Frames:
        return check_frames(v)


class CorrectionIn(BaseModel):
    """A user's correction of a wrong translation. Anonymous: no user id, IP or text is stored."""
    predicted: Optional[str] = Field(default=None, pattern=GLOSS_PATTERN)
    corrected: str = Field(pattern=GLOSS_PATTERN)
    confidence: float = Field(ge=0.0, le=1.0)
    consent: bool
    frames: Optional[Frames] = None

    @field_validator("frames")
    @classmethod
    def _frames(cls, v: Optional[Frames]) -> Optional[Frames]:
        return None if v is None else check_frames(v)


class SentenceIn(BaseModel):
    """Recognised signs to turn into one English sentence. Gloss words only, no other data."""
    glosses: list[str] = Field(min_length=1, max_length=20)

    @field_validator("glosses")
    @classmethod
    def _glosses(cls, v: list[str]) -> list[str]:
        import re
        for g in v:
            if not re.fullmatch(GLOSS_PATTERN, g):
                raise ValueError(f"not a gloss word: {g!r}")
        return v


class GlossIn(BaseModel):
    """A staff member's sentence to translate into sign gloss, and the signs the app can show."""
    text: str = Field(min_length=1, max_length=500)
    motion: list[str] = Field(default_factory=list, max_length=500)   # signs with recorded motion
    card: list[str] = Field(default_factory=list, max_length=1000)    # other known signs (word cards)

    @field_validator("motion", "card")
    @classmethod
    def _signs(cls, v: list[str]) -> list[str]:
        import re
        from .config import GLOSS_PATTERN
        return [g for g in dict.fromkeys(v) if re.match(GLOSS_PATTERN, g) and not g.startswith("FS-")]
