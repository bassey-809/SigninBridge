"""Central configuration for the SignBridge backend.

Everything is read from environment variables so nothing is hard-coded:

    SIGNBRIDGE_DATA         folder where JSON data is stored   (default: backend/data)
    SIGNBRIDGE_ADMIN_TOKEN  if set, admin/write endpoints need  header  X-Admin-Token: <token>
    SIGNBRIDGE_CORS         comma-separated allowed origins     (default: the Vite dev server)
    SIGNBRIDGE_SENTENCE_RATE  AI sentence requests allowed per visitor per minute (default 20)

IMPORTANT: SEQ_LEN and FEATURE_DIM must match frontend/src/config.ts and training/config.py.
"""
from __future__ import annotations

import os
from pathlib import Path

# One recorded sign = SEQ_LEN frames, each frame = FEATURE_DIM numbers.
SEQ_LEN = 30
FEATURE_DIM = 180

# Identifier rules (also protect against path traversal because ids become file names).
ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,39}$"      # phrase packs / phrases / corrections
GLOSS_PATTERN = r"^[A-Z0-9][A-Z0-9-]{0,39}$"   # sign names, e.g. PAIN, THANK-YOU, FS-A


def default_data_dir() -> Path:
    env = os.environ.get("SIGNBRIDGE_DATA")
    if env:
        return Path(env)
    if os.environ.get("VERCEL"):
        # Vercel functions have a read-only disk except /tmp, which is wiped between cold starts:
        # fine for AI sentences, but saved corrections/packs do not persist there.
        return Path("/tmp/signbridge-data")
    return Path(__file__).resolve().parents[1] / "data"


def default_admin_token() -> str | None:
    return os.environ.get("SIGNBRIDGE_ADMIN_TOKEN") or None


def sentence_rate_limit() -> int:
    return int(os.environ.get("SIGNBRIDGE_SENTENCE_RATE", "20"))


def cors_origins() -> list[str]:
    raw = os.environ.get("SIGNBRIDGE_CORS", "http://localhost:5173,http://127.0.0.1:5173")
    return [o.strip() for o in raw.split(",") if o.strip()]
