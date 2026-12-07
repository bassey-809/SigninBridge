"""Shared constants. MUST match frontend/src/config.ts and backend/app/config.py."""

SEQ_LEN = 30          # frames per recorded sign (after trimming and resampling in the browser)
FEATURE_DIM = 180     # numbers per frame: pose 7x3 + left hand 21x3 + right hand 21x3 + face 11x3
