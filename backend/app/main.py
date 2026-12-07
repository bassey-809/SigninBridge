"""SignBridge AI backend (FastAPI).

Run from the backend/ folder:
    uvicorn app.main:app --reload --port 8000
Interactive API docs: http://localhost:8000/docs

The backend never receives video. It only stores phrase packs, the sign library, labelled
landmark sequences (numbers, not images) and consented corrections.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import cors_origins, default_admin_token, default_data_dir
from .routes import router
from .storage import Store

log = logging.getLogger("signbridge")


def create_app(data_dir: Optional[Path | str] = None, admin_token: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="SignBridge AI backend", version="0.1.0")
    app.state.store = Store(data_dir or default_data_dir())
    app.state.admin_token = admin_token if admin_token is not None else default_admin_token()
    if not app.state.admin_token:
        log.warning("SIGNBRIDGE_ADMIN_TOKEN is not set: admin endpoints are OPEN. Fine on a laptop, not for a server.")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-Admin-Token"],
    )
    app.include_router(router, prefix="/api")
    return app


app = create_app()
