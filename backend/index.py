"""Entry point for hosts that look for a top-level ASGI app (e.g. Vercel). Locally use: uvicorn app.main:app"""
from app.main import app  # noqa: F401
